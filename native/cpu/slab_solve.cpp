// Tier-2 plane slab solve (ak_slab_solve in backend.h): per velocity class, right-preconditioned
// restarted GMRES on packed vectors with one classical Gram-Schmidt pass per Arnoldi step (JAX's
// gmres does two), Givens rotations, JAX's breakdown threshold and a restart test on the true
// residual; then the chi readout. A NaN residual ends the class and is reported as NaN.
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "checks.h"
#include "export.h"
#include "pool.h"
#include "slab.h"
#include "slab_operator.h"

namespace {

constexpr int64_t SWEEP_CHUNK = 8192; // doubles per pool task in a vector sweep (64 KiB, in L1/L2)
constexpr int64_t EXTRA_VECTORS = 2;  // b and y next to the restart + 1 basis vectors
constexpr int64_t LANES =
    8; // independent partial sums of a dot product: 4 NEON or 2 AVX2 FMA chains
constexpr double EPS = std::numeric_limits<double>::epsilon(); // jax gmres breakdown threshold
constexpr double MS = 1e3;                                     // ms per s
// report->stage_ms: the AK_SLAB_STAGES operator passes, then sweeps, setup and readout (backend.h).
constexpr int STAGE_SWEEPS = AK_SLAB_STAGES;
constexpr int STAGE_SETUP = STAGE_SWEEPS + 1;
constexpr int STAGE_READOUT = STAGE_SETUP + 1;
static_assert(STAGE_READOUT + 1 == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return MS * std::chrono::duration<double>(Clock::now() - start).count();
}

// Anonymous private mapping of `count` doubles, unmapped on destruction; data() is null on failure.
class Mapping {
  public:
    explicit Mapping(int64_t count) : bytes_(static_cast<std::size_t>(count) * sizeof(double)) {
        void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        data_ = p == MAP_FAILED ? nullptr : static_cast<double*>(p);
    }
    ~Mapping() {
        if (data_ != nullptr) {
            munmap(data_, bytes_);
        } else {
            // nothing mapped
        }
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    double* data() const { return data_; }

  private:
    std::size_t bytes_;
    double* data_ = nullptr;
};

// One class's GMRES: the slab, its tables, vectors of n = g P doubles, and the counters.
struct Krylov {
    const Slab& s;
    ClassTables k;
    int32_t threads;
    int64_t n;
    int32_t restart;
    double* basis; // [restart + 1][n]
    double* b;
    double* y;
    double* delta;
    std::vector<double>& partial; // [chunks][restart + 2] per-chunk sums
    double* stage_ms;
    int64_t calls = 0;
    int64_t moved = 0; // vectors of n doubles read or written by the sweeps
};

double* column(const Krylov& kr, int64_t i) { return kr.basis + i * kr.n; }

int64_t chunk_count(const Krylov& kr) { return (kr.n + SWEEP_CHUNK - 1) / SWEEP_CHUNK; }

// [begin, end) of chunk c.
void chunk_range(const Krylov& kr, int64_t c, int64_t& begin, int64_t& end) {
    begin = c * SWEEP_CHUNK;
    end = std::min(kr.n, begin + SWEEP_CHUNK);
}

// Sums partial[c][0..count) over the chunks in chunk order (the same at any thread count).
void reduce_chunks(const Krylov& kr, int64_t count, double* sums) {
    const int64_t stride = kr.restart + 2;
    std::fill(sums, sums + count, 0.0);
    for (int64_t c = 0; c < chunk_count(kr); ++c) {
        for (int64_t i = 0; i < count; ++i) {
            sums[i] += kr.partial[static_cast<std::size_t>(c * stride + i)];
        }
    }
}

double* chunk_partial(Krylov& kr, int64_t c) { return kr.partial.data() + c * (kr.restart + 2); }

// sum a[e] b[e] over [begin, end) in LANES partial sums, added in a fixed order.
double dot(const double* a, const double* b, int64_t begin, int64_t end) {
    double lanes[LANES] = {};
    int64_t e = begin;
    for (; e + LANES <= end; e += LANES) {
        for (int64_t l = 0; l < LANES; ++l) {
            lanes[l] += a[e + l] * b[e + l];
        }
    }
    double sum = 0.0;
    for (int64_t l = 0; l < LANES; ++l) {
        sum += lanes[l];
    }
    for (; e < end; ++e) {
        sum += a[e] * b[e];
    }
    return sum;
}

// Chunk c of the Gram-Schmidt dots: <V_i, w> for i < count, then <w, w>.
void dots_chunk(Krylov& kr, int64_t count, const double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(kr, c, begin, end);
    double* out = chunk_partial(kr, c);
    for (int64_t i = 0; i < count; ++i) {
        out[i] = dot(column(kr, i), w, begin, end);
    }
    out[count] = dot(w, w, begin, end);
}

// Chunk c of w -= sum_i h_i V_i (i < count), then <w, w> into partial slot 0.
void update_chunk(Krylov& kr, int64_t count, const double* h, double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(kr, c, begin, end);
    for (int64_t i = 0; i < count; ++i) {
        const double* v = column(kr, i);
        const double hi = h[i];
        for (int64_t e = begin; e < end; ++e) {
            w[e] -= hi * v[e];
        }
    }
    chunk_partial(kr, c)[0] = dot(w, w, begin, end);
}

// Chunk c of r = b - r, then <r, r> into partial slot 0.
void residual_chunk(Krylov& kr, double* r, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(kr, c, begin, end);
    for (int64_t e = begin; e < end; ++e) {
        r[e] = kr.b[e] - r[e];
    }
    chunk_partial(kr, c)[0] = dot(r, r, begin, end);
}

// Chunk c of y += sum_i z_i V_i (i < count).
void correct_chunk(Krylov& kr, int64_t count, const double* z, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(kr, c, begin, end);
    for (int64_t i = 0; i < count; ++i) {
        const double* v = column(kr, i);
        for (int64_t e = begin; e < end; ++e) {
            kr.y[e] += z[i] * v[e];
        }
    }
}

void scale_chunk(Krylov& kr, double factor, double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(kr, c, begin, end);
    for (int64_t e = begin; e < end; ++e) {
        w[e] *= factor;
    }
}

// h[0..count) = <V_i, w>; returns |w|.
double gram_dots(Krylov& kr, int64_t count, const double* w, double* h) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr), kr.threads, 1,
                 [&](int64_t c, int32_t) { dots_chunk(kr, count, w, c); });
    reduce_chunks(kr, count + 1, h);
    const double norm = std::sqrt(h[count]);
    kr.moved += count + 1;
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return norm;
}

// w -= sum_i h_i V_i; returns |w|.
double gram_update(Krylov& kr, int64_t count, const double* h, double* w) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr), kr.threads, 1,
                 [&](int64_t c, int32_t) { update_chunk(kr, count, h, w, c); });
    double sum = 0.0;
    reduce_chunks(kr, 1, &sum);
    kr.moved += count + 2;
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return std::sqrt(sum);
}

// r = b - r; returns |r|.
double residual_sweep(Krylov& kr, double* r) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr), kr.threads, 1,
                 [&](int64_t c, int32_t) { residual_chunk(kr, r, c); });
    double sum = 0.0;
    reduce_chunks(kr, 1, &sum);
    kr.moved += 3;
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return std::sqrt(sum);
}

void correct_sweep(Krylov& kr, int64_t count, const double* z) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr), kr.threads, 1,
                 [&](int64_t c, int32_t) { correct_chunk(kr, count, z, c); });
    kr.moved += count + 2;
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
}

void scale_sweep(Krylov& kr, double factor, double* w) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr), kr.threads, 1,
                 [&](int64_t c, int32_t) { scale_chunk(kr, factor, w, c); });
    kr.moved += 2;
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
}

// out = A M y; stores delta = M y when `stored` is not null.
void apply_operator(Krylov& kr, const double* y, double* out, double* stored) {
    convolve_box(kr.s, OperatorRows(kr.s, kr.k, y, out, stored), kr.s.n_ground, kr.threads,
                 kr.stage_ms);
    ++kr.calls;
}

// jax gmres _givens_rotation (real): the rotation that zeroes b against a.
void givens(double a, double b, double& cs, double& sn) {
    if (b == 0.0) {
        cs = 1.0;
        sn = 0.0;
    } else if (std::abs(a) < std::abs(b)) {
        const double t = -a / b, r = 1.0 / std::sqrt(1.0 + t * t);
        cs = r * t;
        sn = r;
    } else {
        const double t = -b / a, r = 1.0 / std::sqrt(1.0 + t * t);
        cs = r;
        sn = r * t;
    }
}

void rotate(double* h, int64_t i, double cs, double sn) {
    const double x = h[i], y = h[i + 1];
    h[i] = cs * x - sn * y;
    h[i + 1] = sn * x + cs * y;
}

// The small problem of one Arnoldi cycle: R column-major [restart][restart + 1], beta, rotations.
struct Hessenberg {
    std::vector<double> r, beta, cs, sn;
    explicit Hessenberg(int32_t restart)
        : r(static_cast<std::size_t>(restart) * (static_cast<std::size_t>(restart) + 1)),
          beta(static_cast<std::size_t>(restart) + 1), cs(static_cast<std::size_t>(restart)),
          sn(static_cast<std::size_t>(restart)) {}
};

// Rotates column h (k + 2 entries) by the previous rotations and a new one; updates beta.
void triangularise(Hessenberg& hs, int64_t k, double* h) {
    for (int64_t i = 0; i < k; ++i) {
        rotate(h, i, hs.cs[static_cast<std::size_t>(i)], hs.sn[static_cast<std::size_t>(i)]);
    }
    double cs = 0.0, sn = 0.0;
    givens(h[k], h[k + 1], cs, sn);
    hs.cs[static_cast<std::size_t>(k)] = cs;
    hs.sn[static_cast<std::size_t>(k)] = sn;
    rotate(h, k, cs, sn);
    rotate(hs.beta.data(), k, cs, sn);
}

// z = R^-1 beta over the first `count` rows (back substitution).
void back_substitute(const Hessenberg& hs, int64_t count, int32_t restart, double* z) {
    const int64_t ld = restart + 1;
    for (int64_t i = count - 1; i >= 0; --i) {
        double sum = hs.beta[static_cast<std::size_t>(i)];
        for (int64_t j = i + 1; j < count; ++j) {
            sum -= hs.r[static_cast<std::size_t>(j * ld + i)] * z[j];
        }
        z[i] = sum / hs.r[static_cast<std::size_t>(i * ld + i)];
    }
}

// One Arnoldi cycle from V_0 = r / |r| (V_0 holds r on entry); y += V z. Returns nothing: the
// caller recomputes the true residual.
void arnoldi_cycle(Krylov& kr, Hessenberg& hs, double r_norm, double atol) {
    const int64_t ld = kr.restart + 1;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    scale_sweep(kr, 1.0 / r_norm, column(kr, 0));
    std::vector<double> h(static_cast<std::size_t>(ld) + 1);
    int64_t used = 0;
    for (int64_t k = 0; k < kr.restart; ++k) {
        double* w = column(kr, k + 1);
        apply_operator(kr, column(kr, k), w, nullptr);
        const double before = gram_dots(kr, k + 1, w, h.data());
        const double after = gram_update(kr, k + 1, h.data(), w);
        const bool breakdown = !(after > EPS * before);
        if (!breakdown) {
            scale_sweep(kr, 1.0 / after, w);
            h[static_cast<std::size_t>(k + 1)] = after;
        } else {
            h[static_cast<std::size_t>(k + 1)] = 0.0; // jax _safe_normalize: no new direction
        }
        triangularise(hs, k, h.data());
        std::copy(h.begin(), h.begin() + k + 1, hs.r.begin() + k * ld);
        used = k + 1;
        if (breakdown || !(std::abs(hs.beta[static_cast<std::size_t>(k + 1)]) > atol)) {
            break;
        } else {
            // keep extending the basis
        }
    }
    std::vector<double> z(static_cast<std::size_t>(used));
    back_substitute(hs, used, kr.restart, z.data());
    correct_sweep(kr, used, z.data());
}

double norm(Krylov& kr, const double* v) {
    double sum = 0.0;
    return gram_dots(kr, 0, v, &sum);
}

// Right-hand side b of the class into kr.b; its pass times go to the setup stage.
void build_rhs(Krylov& kr, const double* thermal) {
    double ms[AK_SLAB_STAGES] = {};
    convolve_box(kr.s, DriveRows(kr.s, kr.k, thermal, kr.b), kr.s.n_ground, kr.threads, ms);
    kr.stage_ms[STAGE_SETUP] += std::accumulate(ms, ms + AK_SLAB_STAGES, 0.0);
}

// GMRES for one class; returns its true relative residual (0 for b = 0).
double solve_class(Krylov& kr, const ak_slab_problem& problem, const double* initial, double tau) {
    build_rhs(kr, problem.thermal);
    const double b_norm = norm(kr, kr.b);
    if (b_norm == 0.0) {
        std::fill(kr.delta, kr.delta + kr.n, 0.0);
        return 0.0;
    }
    const double atol = problem.tolerance * b_norm;
    double* r = column(kr, 0);
    if (initial != nullptr) {
        const Clock::time_point start = Clock::now();
        warm_start(kr.s, kr.k, tau, initial, kr.y, kr.threads);
        kr.stage_ms[STAGE_SETUP] += elapsed_ms(start);
        apply_operator(kr, kr.y, r, kr.delta);
    } else {
        std::fill(kr.y, kr.y + kr.n, 0.0);
        std::fill(kr.delta, kr.delta + kr.n, 0.0);
        std::fill(r, r + kr.n, 0.0); // A M 0 = 0: no operator call
    }
    double r_norm = residual_sweep(kr, r);
    Hessenberg hs(kr.restart);
    // NaN > atol is false: a NaN residual (NaN intensity or initial) ends the class, checked per
    // restart
    for (int32_t outer = 0; outer < problem.max_restarts && r_norm > atol; ++outer) {
        arnoldi_cycle(kr, hs, r_norm, atol);
        apply_operator(kr, kr.y, r, kr.delta);
        r_norm = residual_sweep(kr, r);
    }
    return r_norm / b_norm;
}

ak_status check_problem(const Slab& s, const ak_slab_problem* p, const double* initial,
                        const double* deviation, const double* chi, const ak_slab_report* report) {
    if (p == nullptr || deviation == nullptr || chi == nullptr || report == nullptr ||
        p->intensity == nullptr || p->node_index == nullptr || p->node_weight == nullptr ||
        p->thermal == nullptr || p->readout == nullptr || p->trace == nullptr) {
        return AK_E_ARG;
    }
    if (p->restart < 1 || p->restart > AK_SLAB_MAX_RESTART || p->max_restarts < 0) {
        return AK_E_ARG;
    }
    const bool all_aligned = aligned(p->intensity) && aligned(p->node_index) &&
                             aligned(p->node_weight) && aligned(p->thermal) &&
                             aligned(p->readout) && aligned(p->trace) && aligned(initial) &&
                             aligned(deviation) && aligned(chi) && aligned(report);
    if (!all_aligned) {
        return AK_E_ALIGN;
    }
    return s.n_ground <= MAX_GROUND ? AK_OK : AK_E_SHAPE;
}

// The larger residual, NaN if either is (std::max(0.0, NaN) is 0.0).
double worst(double a, double b) { return std::isnan(a) || a > b ? a : b; }

// Every class, then chi; the slab's lock is held.
ak_status solve(Slab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const int32_t threads = apply_threads(s, ctx);
    Clock::time_point start = Clock::now();
    report.tau = dwell_time(s, p.intensity, threads, nullptr);
    const ak_status prepared = prepare(s, ctx, report.tau, p.node_index, p.node_weight);
    report.stage_ms[STAGE_SETUP] += elapsed_ms(start);
    if (prepared != AK_OK) {
        return prepared;
    }
    const int64_t n = s.n_ground * s.pixels;
    const int64_t restart = p.restart; // int64 before the arithmetic below
    const Mapping vectors((restart + 1 + EXTRA_VECTORS) * n);
    if (vectors.data() == nullptr) {
        return AK_E_MEMORY;
    }
    std::vector<double> partial(
        static_cast<std::size_t>((n + SWEEP_CHUNK - 1) / SWEEP_CHUNK * (restart + 2)));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        double* basis = vectors.data();
        Krylov kr{s,
                  class_tables(s, v),
                  threads,
                  n,
                  p.restart,
                  basis,
                  basis + (restart + 1) * n,
                  basis + (restart + 2) * n,
                  deviation + v * n,
                  partial,
                  report.stage_ms};
        const double residual =
            solve_class(kr, p, initial != nullptr ? initial + v * n : nullptr, report.tau);
        report.residual = worst(report.residual, residual);
        report.operator_calls += kr.calls;
        report.sweep_bytes += kr.moved * n * static_cast<int64_t>(sizeof(double));
    }
    start = Clock::now();
    const ChiTables tables{p.thermal, p.readout, p.trace};
    chi_readout(s, tables, deviation, chi, threads);
    report.stage_ms[STAGE_READOUT] += elapsed_ms(start);
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_slab_solve(ak_slab slab, const ak_context* ctx,
                                             const ak_slab_problem* problem, const double* initial,
                                             double* deviation, double* chi,
                                             ak_slab_report* report) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context_f64(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_problem(*found, problem, initial, deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
        *report = ak_slab_report{};
        std::lock_guard<std::mutex> hold(found->busy);
        return solve(*found, *ctx, *problem, initial, deviation, chi, *report);
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
