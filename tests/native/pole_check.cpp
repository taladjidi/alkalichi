// Driver of the pole setup (native/cpu/poles.h) for tests/test_schur.py, linked with poles.cpp,
// checks.cpp, pool.cpp, schur.cpp and lapack.cpp. It replaces plan.cpp by its own find_plan, so a
// class's reduced system is set directly: n_even = n_odd = rank_eo = rank_oe = k, A_ee = A_oo = I,
// P_e = P_o = Q_o = I, Q_e = M, b_e = q and r_o = -t give H = M, q and t (poles.cpp,
// build_reduced). The LAPACK routines are bound to stubs that abort: the Schur path (n_dir = 0)
// never calls them. Modes (argv[1]):
//   poles: reads a count, then per case k, cond_max, M (k x k, column-major), q (k) and t (k
//     pairs re, im); prints the info of schur_reduce on M, the return of ak_poles, then the
//     return, status, slope, cubic, mu and gamma (re, im pairs) of run_poles, which skips the
//     argument checks (so it runs below MIN_RANK).
//   memory: prints the return of ak_poles on a warm pool, then while every operator new throws
//     std::bad_alloc on a plan of new sizes (thread_work reallocates), then again unarmed.
//   getrs: prints how many solutions of small_getrs with several right-hand sides differ in any
//     bit from the same columns solved one at a time (small.h), over GETRS_SYSTEMS systems.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <random>
#include <string_view>
#include <vector>

#include "alkalichi/backend.h"
#include "lapack.h"
#include "plan.h"
#include "poles.h"
#include "schur.h"
#include "small.h"

namespace {

constexpr int SCRATCH_PER_ORDER = 2;      // hessenberg_reduce scratch: 2 n entries (schur.h)
constexpr int SCHUR_ROWS = 1;             // rows carried by the Schur check of M: q alone
constexpr int MEMORY_CLASSES = 8;         // velocity classes of the memory mode
constexpr int MEMORY_THREADS[] = {1, 2};  // inline, then through the pool
constexpr int WARM_RANK = 3;              // memory mode: rank of the warm plan (MIN_RANK)
constexpr int COLD_RANK = 4;              // memory mode: a rank the threads have no scratch for
constexpr uint64_t GETRS_SEED = 20261203; // std::mt19937_64 seed (SEED of test_schur.py)
constexpr int GETRS_SYSTEMS = 2000;       // random systems of the getrs mode
constexpr int GETRS_MAX_ORDER = 29;   // largest sector block the setup solves (small.h, n <= 29)
constexpr int GETRS_MAX_COLUMNS = 18; // rank_eo + 1 of the owner cell (rank 17)
constexpr int USAGE_ERROR = 2;        // exit status on a bad mode or input

std::atomic<bool> armed{false}; // operator new throws std::bad_alloc while set
std::deque<Plan> plans;         // ak_plan id = index; a deque keeps the pointers valid

[[noreturn]] void unexpected_lapack() {
    std::fputs("pole_check: a LAPACK routine was called on the Schur path\n", stderr);
    std::abort();
}
void stub_dgeev(const char*, const char*, const int*, double*, const int*, double*, double*,
                double*, const int*, double*, const int*, double*, const int*, int*) {
    unexpected_lapack();
}
void stub_zgetrf(const int*, const int*, cd*, const int*, int*, int*) { unexpected_lapack(); }
void stub_zgetrs(const char*, const int*, const int*, cd*, const int*, const int*, cd*, const int*,
                 int*) {
    unexpected_lapack();
}
void stub_zgecon(const char*, const int*, cd*, const int*, const double*, double*, cd*, double*,
                 int*) {
    unexpected_lapack();
}
const ak_lapack STUBS{stub_dgeev, stub_zgetrf, stub_zgetrs, stub_zgecon};

// The k x k identity, column-major.
std::vector<double> identity(int k) {
    std::vector<double> a(static_cast<std::size_t>(k) * k, 0.0);
    for (int i = 0; i < k; ++i) {
        a[static_cast<std::size_t>(i) * k + i] = 1.0;
    }
    return a;
}

// A plan whose class at theta = (1, 0, ...) reduces to H = m, q and t (file comment).
ak_plan add_plan(int k, const std::vector<double>& m, const std::vector<double>& q,
                 const std::vector<cd>& t) {
    Plan p;
    p.n_even = p.n_odd = p.rank_eo = p.rank_oe = k;
    for (int term = 0; term < AK_TERMS; ++term) {
        p.dense_ee[term].assign(static_cast<std::size_t>(k) * k, 0.0);
        p.dense_oo[term].assign(static_cast<std::size_t>(k) * k, 0.0);
        p.rhs_even[term].assign(static_cast<std::size_t>(k), 0.0);
    }
    p.dense_ee[0] = identity(k);
    p.dense_oo[0] = identity(k);
    p.rhs_even[0] = q;
    for (const cd ti : t) {
        p.readout_odd.push_back(-ti.real());
        p.readout_odd.push_back(-ti.imag());
    }
    p.p_e = p.p_o = p.q_o = identity(k);
    p.q_e = m;
    plans.push_back(std::move(p));
    return static_cast<ak_plan>(plans.size() - 1);
}

// Outputs of n_velocity classes of rank k.
struct Outputs {
    std::vector<cd> mu, gamma, slope, cubic;
    std::vector<int32_t> status;
    Outputs(int64_t n_velocity, int k)
        : mu(n_velocity * k), gamma(n_velocity * k), slope(n_velocity), cubic(n_velocity),
          status(n_velocity) {}
    PoleOut out() { return {mu.data(), gamma.data(), slope.data(), cubic.data(), status.data()}; }
};

// The class theta = (1, 0, ...) repeated n_velocity times.
std::vector<double> unit_theta(int64_t n_velocity) {
    std::vector<double> theta(n_velocity * AK_TERMS, 0.0);
    for (int64_t v = 0; v < n_velocity; ++v) {
        theta[v * AK_TERMS] = 1.0;
    }
    return theta;
}

ak_context host_context(int32_t n_threads, double cond_max) {
    return {nullptr, AK_HOST, n_threads, AK_F64, cond_max};
}

// ak_poles on n_velocity classes of theta; allocates nothing itself (memory mode).
ak_status call_poles(ak_plan id, const ak_context& ctx, const std::vector<double>& theta,
                     Outputs& o) {
    const auto n_velocity = static_cast<int64_t>(o.status.size());
    return ak_poles(id, &ctx, n_velocity, theta.data(), 0, nullptr,
                    reinterpret_cast<double*>(o.mu.data()),
                    reinterpret_cast<double*>(o.gamma.data()), nullptr, nullptr,
                    reinterpret_cast<double*>(o.slope.data()),
                    reinterpret_cast<double*>(o.cubic.data()), nullptr, nullptr, o.status.data());
}

bool read_values(double* values, int count) {
    for (int i = 0; i < count; ++i) {
        if (std::scanf("%lf", &values[i]) != 1) {
            return false;
        }
    }
    return true;
}

// info of schur_reduce on a copy of m (n = k), carrying the row q.
int schur_info(int k, std::vector<double> m, std::vector<double> q) {
    std::vector<double> scratch(static_cast<std::size_t>(SCRATCH_PER_ORDER) * k);
    std::vector<double> wr(k), wi(k);
    hessenberg_reduce(k, m.data(), SCHUR_ROWS, q.data(), scratch.data());
    return schur_reduce(k, m.data(), wr.data(), wi.data(), SCHUR_ROWS, q.data());
}

void print_complex(const std::vector<cd>& values) {
    for (const cd x : values) {
        std::printf("%.17g %.17g\n", x.real(), x.imag());
    }
}

// One case of the poles mode; false on a bad input.
bool pole_case() {
    int k = 0;
    double cond_max = 0.0;
    if (std::scanf("%d %lf", &k, &cond_max) != 2 || k < 1) {
        return false;
    }
    std::vector<double> m(static_cast<std::size_t>(k) * k), q(k), t_parts(AK_COMPLEX_PARTS * k);
    if (!read_values(m.data(), k * k) || !read_values(q.data(), k) ||
        !read_values(t_parts.data(), AK_COMPLEX_PARTS * k)) {
        return false;
    }
    std::vector<cd> t(k);
    std::memcpy(t.data(), t_parts.data(), t_parts.size() * sizeof(double));
    const ak_plan id = add_plan(k, m, q, t);
    const ak_context ctx = host_context(1, cond_max);
    Outputs checked(1, k);
    Outputs o(1, k);
    const std::vector<double> theta = unit_theta(1);
    const ak_status run = run_poles(plans[id], STUBS, ctx, 1, theta.data(), Directions{}, o.out());
    std::printf("%d\n%d\n%d\n%d\n", schur_info(k, m, q), call_poles(id, ctx, theta, checked), run,
                o.status[0]);
    print_complex(o.slope);
    print_complex(o.cubic);
    print_complex(o.mu);
    print_complex(o.gamma);
    return true;
}

int poles_mode() {
    int count = 0;
    if (std::scanf("%d", &count) != 1) {
        return USAGE_ERROR;
    }
    for (int c = 0; c < count; ++c) {
        if (!pole_case()) {
            return USAGE_ERROR;
        }
    }
    return 0;
}

// A plan with H = diag(1, ..., k), q = 1 and t = 1.
ak_plan diagonal_plan(int k) {
    std::vector<double> m(static_cast<std::size_t>(k) * k, 0.0);
    for (int i = 0; i < k; ++i) {
        m[static_cast<std::size_t>(i) * k + i] = i + 1.0;
    }
    return add_plan(k, m, std::vector<double>(k, 1.0), std::vector<cd>(k, 1.0));
}

int memory_mode() {
    for (const int32_t n_threads : MEMORY_THREADS) {
        const ak_context ctx = host_context(n_threads, 0.0);
        const ak_plan warm = diagonal_plan(WARM_RANK);
        const ak_plan cold = diagonal_plan(COLD_RANK + n_threads); // new sizes at every pass
        Outputs warm_out(MEMORY_CLASSES, WARM_RANK);
        Outputs cold_out(MEMORY_CLASSES, COLD_RANK + n_threads);
        const std::vector<double> theta = unit_theta(MEMORY_CLASSES);
        const ak_status before = call_poles(warm, ctx, theta, warm_out);
        armed.store(true);
        const ak_status during = call_poles(cold, ctx, theta, cold_out);
        armed.store(false);
        const ak_status after = call_poles(cold, ctx, theta, cold_out);
        std::printf("%d %d %d\n", before, during, after);
    }
    return 0;
}

// Random n x nrhs system solved at once and column by column; true when they agree bitwise.
bool getrs_agrees(std::mt19937_64& rng, int n, int nrhs) {
    std::normal_distribution<double> normal;
    std::vector<double> a(static_cast<std::size_t>(n) * n), b(static_cast<std::size_t>(n) * nrhs);
    for (double& x : a) {
        x = normal(rng);
    }
    for (double& x : b) {
        x = normal(rng);
    }
    std::vector<int> piv(n);
    if (small_getrf(n, a.data(), piv.data()) != 0) {
        return true; // singular: nothing to solve (probability zero)
    } else {
        std::vector<double> one = b;
        small_getrs(n, nrhs, a.data(), piv.data(), b.data());
        for (int c = 0; c < nrhs; ++c) {
            small_getrs(n, 1, a.data(), piv.data(), one.data() + static_cast<std::size_t>(c) * n);
        }
        return std::memcmp(b.data(), one.data(), b.size() * sizeof(double)) == 0;
    }
}

int getrs_mode() {
    std::mt19937_64 rng(GETRS_SEED);
    std::uniform_int_distribution<int> order(1, GETRS_MAX_ORDER);
    std::uniform_int_distribution<int> columns(1, GETRS_MAX_COLUMNS);
    int differ = 0;
    for (int s = 0; s < GETRS_SYSTEMS; ++s) {
        const int n = order(rng);
        differ += getrs_agrees(rng, n, columns(rng)) ? 0 : 1;
    }
    std::printf("%d\n", differ);
    return 0;
}

} // namespace

// The driver's plans in place of plan.cpp's registry.
const Plan* find_plan(ak_plan id) {
    return id >= 0 && id < static_cast<ak_plan>(plans.size()) ? &plans[id] : nullptr;
}

// Global allocation that fails on demand (memory mode).
void* operator new(std::size_t size) {
    if (armed.load()) {
        throw std::bad_alloc();
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t /*size*/) noexcept { std::free(p); }

int main(int argc, char** argv) {
    if (ak_cpu_set_lapack(&STUBS) != AK_OK || argc != 2) {
        return USAGE_ERROR;
    }
    const std::string_view mode = argv[1];
    if (mode == "poles") {
        return poles_mode();
    }
    if (mode == "memory") {
        return memory_mode();
    }
    if (mode == "getrs") {
        return getrs_mode();
    }
    return USAGE_ERROR;
}
