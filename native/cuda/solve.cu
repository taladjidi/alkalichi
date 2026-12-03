// Tier-2 plane slab solve on the GPU (ak_slab_solve of alkalichi/cuda.h): per velocity class,
// right-preconditioned restarted GMRES with the semantics of the CPU solver
// (native/cpu/slab_solve.cpp, jax.scipy.sparse.linalg.gmres): the vectors and their sweeps on the
// device, the Hessenberg on the host (native/cpu/hessenberg.h). The basis is kept unnormalised,
// V_i = scale_i U_i: the operator takes scale_i, the dots and the updates take it in their
// coefficients, so no sweep rescales a vector. As on the CPU, a cycle whose estimate meets the
// tolerance forms its residual from its basis; if that meets the tolerance too, the class ends
// with delta = M y and no operator call, else the operator recomputes the true residual.
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "hessenberg.h"
#include "slab.h"
#include "sweeps.h"

namespace {

constexpr int64_t EXTRA_VECTORS = 3; // b, y and M y next to the restart + 1 basis vectors
// report->stage_ms: the AK_SLAB_STAGES operator passes, then sweeps, setup and readout (backend.h).
constexpr int STAGE_SWEEPS = AK_SLAB_STAGES;
constexpr int STAGE_SETUP = STAGE_SWEEPS + 1;
constexpr int STAGE_READOUT = STAGE_SETUP + 1;
constexpr int STAGE_END = STAGE_READOUT + 1; // closes the last stage; never accumulated
static_assert(STAGE_END == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");

// One solve's device vectors: the basis [restart + 1][n], then b, y and M y.
struct Vectors {
    int64_t n;
    Device<double> data;
    Vectors(int64_t n_, int64_t restart)
        : n(n_), data(device<double>((restart + 1 + EXTRA_VECTORS) * n_)) {}
};

// One class's GMRES: the slab, the stream, the vectors, the scales of the basis and the counters.
struct Krylov {
    const CudaSlab& s;
    cudaStream_t stream;
    StageClock& clock;
    Sweeps& sweeps;
    int64_t v;
    int64_t n;
    int32_t restart;
    double* basis; // [restart + 1][n] U_i
    double* b;
    double* y;
    double* stored; // M y of the operator calls; the formed residual
    double* delta;
    std::vector<double> scale; // [restart + 1] V_i = scale_i U_i
    double* stage_ms;          // report->stage_ms
    int64_t calls = 0;
    int64_t moved = 0;   // vectors of n doubles read or written by the sweeps
    bool formed = false; // the class ended on its formed residual
};

double* column(const Krylov& kr, int64_t i) { return kr.basis + i * kr.n; }

// out = A M (scale y); stores M y in `stored`.
void apply(Krylov& kr, const double* y, double scale, double* stored, double* out) {
    apply_operator(kr.s, kr.stream, kr.clock, kr.v, y, scale, stored, out);
    ++kr.calls;
}

// h_i = V_i . w for i < count; returns |w|.
double gram_dots(Krylov& kr, int64_t count, const double* w, double* h) {
    kr.clock.mark(STAGE_SWEEPS);
    dots(kr.sweeps, kr.stream, kr.basis, count, kr.n, w, h);
    for (int64_t i = 0; i < count; ++i) {
        h[i] *= kr.scale[static_cast<std::size_t>(i)];
    }
    kr.moved += dots_moved(count);
    return std::sqrt(h[count]);
}

// w -= sum_i h_i V_i (i < count); returns |w|.
double gram_update(Krylov& kr, int64_t count, const double* h, double* w) {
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
void correct(Krylov& kr, int64_t count, const double* z) {
    std::vector<double> c(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        c[static_cast<std::size_t>(i)] = -z[i] * kr.scale[static_cast<std::size_t>(i)];
    }
    kr.clock.mark(STAGE_SWEEPS);
    update(kr.sweeps, kr.stream, kr.basis, count, kr.n, c.data(), kr.y);
    kr.moved += update_moved(count);
}

// U_0 = A M y - b = -r, delta = M y; returns |r|. scale_0 = -1 / |r| then makes V_0 = r / |r|.
double residual(Krylov& kr) {
    apply(kr, kr.y, 1.0, kr.delta, column(kr, 0));
    kr.clock.mark(STAGE_SWEEPS);
    const double one[1] = {1.0};
    kr.moved += update_moved(1);
    return update(kr.sweeps, kr.stream, kr.b, 1, kr.n, one, column(kr, 0));
}

// One Arnoldi cycle from V_0 = sign U_0 / r_norm: the basis and the small problem. Returns how
// it ended; update_solution then moves y.
Cycle arnoldi_cycle(Krylov& kr, Hessenberg& hs, double r_norm, double sign, double atol) {
    const int64_t ld = kr.restart + 1;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    kr.scale[0] = sign / r_norm;
    std::vector<double> h(static_cast<std::size_t>(ld) + 1);
    Cycle cycle{0, false};
    for (int64_t k = 0; k < kr.restart; ++k) {
        double* w = column(kr, k + 1);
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
std::optional<double> update_solution(Krylov& kr, const Hessenberg& hs, const Cycle& cycle,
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
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(double);
    check(cudaMemsetAsync(kr.stored, 0, bytes, kr.stream));
    kr.moved += 1 + update_moved(count);
    return update(kr.sweeps, kr.stream, kr.basis, count, kr.n, c.data(), kr.stored);
}

// GMRES for one class; returns its residual relative to tau |m (S - S0) p_th| (0 for a zero
// drive), as the CPU's: b - A M y from the operator, or formed from the last cycle's basis when
// that met the tolerance.
double solve_class(Krylov& kr, const ak_slab_problem& problem, const double* thermal,
                   const double* initial, double tau) {
    kr.clock.mark(STAGE_SETUP);
    build_rhs(kr.s, kr.stream, kr.v, thermal, kr.b, column(kr, 0)); // V_0 holds the drive till r0
    double b_dot[1] = {0.0}, drive_dot[1] = {0.0};
    kr.clock.mark(STAGE_SWEEPS);
    dots(kr.sweeps, kr.stream, nullptr, 0, kr.n, column(kr, 0), drive_dot);
    dots(kr.sweeps, kr.stream, nullptr, 0, kr.n, kr.b, b_dot);
    kr.moved += 2 * dots_moved(0);
    const double reference = tau * std::sqrt(drive_dot[0]); // the deviation the drive builds in tau
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(double);
    if (reference == 0.0) {
        check(cudaMemsetAsync(kr.delta, 0, bytes, kr.stream));
        return 0.0;
    }
    const double atol = problem.tolerance * reference;
    double r_norm = std::sqrt(b_dot[0]), sign = 1.0;
    if (initial != nullptr) {
        kr.clock.mark(STAGE_SETUP);
        warm_start(kr.s, kr.stream, kr.v, tau, initial, kr.y);
        r_norm = residual(kr);
        sign = -1.0;
    } else { // A M 0 = 0: r = b, no operator call
        check(cudaMemsetAsync(kr.y, 0, bytes, kr.stream));
        check(cudaMemsetAsync(kr.delta, 0, bytes, kr.stream));
        check(cudaMemcpyAsync(column(kr, 0), kr.b, bytes, cudaMemcpyDeviceToDevice, kr.stream));
    }
    Hessenberg hs(kr.restart);
    for (int32_t outer = 0; outer < problem.max_restarts && r_norm > atol; ++outer) {
        const Cycle cycle = arnoldi_cycle(kr, hs, r_norm, sign, atol);
        const std::optional<double> formed = update_solution(kr, hs, cycle, atol);
        if (formed.has_value() && *formed <= atol) {
            apply_preconditioner(kr.s, kr.stream, kr.v, kr.y, kr.delta); // no operator call
            kr.moved += 2;
            kr.formed = true;
            r_norm = *formed;
        } else {
            r_norm = residual(kr); // the true residual, the next cycle's r0
            sign = -1.0;
        }
    }
    return r_norm / reference;
}

// The problem's host arrays the kernels read, on the device.
struct ProblemTables {
    Device<double> intensity, thermal, readout, trace;
    ProblemTables(const CudaSlab& s, const ak_slab_problem& p, cudaStream_t stream)
        : intensity(device_copy(p.intensity, s.window_x * s.window_y, stream)),
          thermal(device_copy(p.thermal, s.n_ground, stream)),
          readout(device_copy(p.readout, PARTS * s.n_nodes * s.n_velocity * s.n_ground, stream)),
          trace(device_copy(p.trace, s.n_nodes * s.n_velocity * s.n_ground, stream)) {}
};

// chi of the deviation into the host array chi.
void read_chi(const CudaSlab& s, cudaStream_t stream, const ProblemTables& tables,
              const double* deviation, double* chi) {
    const int64_t count = PARTS * s.window_x * s.window_y;
    Device<double> device_chi = device<double>(count);
    chi_readout(s, stream, {tables.thermal.get(), tables.readout.get(), tables.trace.get()},
                deviation, device_chi.get());
    check(cudaMemcpyAsync(chi, device_chi.get(), count * sizeof(double), cudaMemcpyDeviceToHost,
                          stream));
    check(cudaStreamSynchronize(stream));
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
    const int64_t n = s.n_ground * s.pixels;
    const int64_t restart = p.restart; // int64 before the arithmetic below
    Vectors vectors(n, restart);
    Sweeps sweeps(restart);
    double* basis = vectors.data.get();
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        Krylov kr{s,
                  stream,
                  clock,
                  sweeps,
                  v,
                  n,
                  p.restart,
                  basis,
                  basis + (restart + 1) * n,
                  basis + (restart + 2) * n,
                  basis + (restart + 3) * n,
                  deviation + v * n,
                  std::vector<double>(static_cast<std::size_t>(restart) + 1),
                  report.stage_ms};
        const double residual =
            solve_class(kr, p, tables.thermal.get(), initial != nullptr ? initial + v * n : nullptr,
                        report.tau);
        report.residual = worst(report.residual, residual);
        report.operator_calls += kr.calls;
        report.formed_classes += kr.formed ? 1 : 0;
        report.sweep_bytes += kr.moved * n * static_cast<int64_t>(sizeof(double));
    }
    clock.mark(STAGE_READOUT);
    read_chi(s, stream, tables, deviation, chi);
    clock.mark(STAGE_END);
    clock.add_to(report.stage_ms);
    return AK_OK;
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
        const ak_status context = check_device_context(ctx);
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
