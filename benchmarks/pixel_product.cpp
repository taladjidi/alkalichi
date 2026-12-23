// Single-threaded micro-benchmark of the two-axis pixel product matvec_bilinear (slab_pixel.h) at
// g = 10: five variants of the same arithmetic (runtime: the production loop; unrolled; local
// accumulators; vector: 4 + 4 + 2 doubles in registers; pairs: five 2-double registers), by table
// size and access pattern. Tests whether the store/reload of out[i] between columns, not FMA
// throughput, limits the production kernel. Every kernel sits behind a non-inlined call shaped like
// production's precondition/pump. One JSON line per configuration on stdout.
// Build lines: benchmarks/README.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "slab_pixel.h"

// G and WINDOW: benchmarks/profiles/2026-12-05-chi-maps.md "Levers, ranked by gain on an
// NLSE (warm) slab".
constexpr int G = 10;                       // ground states of the two-beam slab
constexpr int64_t WINDOW = 256;             // window side [pixels]
constexpr int64_t PIXELS = WINDOW * WINDOW; // pixels per sweep
constexpr int ROUNDS = 20;                  // timed sweeps per configuration and variant
// Table nodes per intensity axis: 25.0 KiB, 400 KiB, 2.69 MiB, 25.0 MiB for two tables, against L1d
// 32 KiB, L2 512 KiB per core, L3 4 MiB (lscpu, Ryzen 3 4100, 2026-12-08).
constexpr int64_t TABLE_SIDES[] = {4, 16, 42, 128};
constexpr double FLUID_WAIST = WINDOW / 4.0;  // 1/e^2 radius of the fluid intensity [pixels]
constexpr double DEFECT_WAIST = WINDOW / 8.0; // 1/e^2 radius of the defect intensity [pixels]
constexpr double LOWEST_NODE = 1e-4; // first non-zero node [fraction of the peak intensity 1]
constexpr uint64_t SEED = 1;         // std::mt19937_64 seed
// Largest |difference| to the reference sweep, relative to the largest |reference output|.
constexpr double TOLERANCE = 1e-12;
constexpr double GAUSSIAN_EXPONENT = 2.0; // exp(-2 r^2 / w^2) of a Gaussian beam intensity
constexpr double HALF = 0.5;
constexpr double ONE = 1.0;
constexpr double ZERO = 0.0;
constexpr int64_t BLOCK = G * G;                                  // doubles per table block
constexpr double FLOPS_PER_PIXEL = 2.0 * (4.0 * G + 8.0 * G * G); // two products
constexpr double BYTES_PER_DOUBLE = sizeof(double);
constexpr double TABLES = 2.0; // inverse and generator
constexpr int VARIANT_COUNT = 5;
constexpr int PAIRS = G / 2;       // Pair registers in a column
constexpr int64_t SECOND_QUAD = 4; // first row of the second Quad
constexpr int64_t PAIR_ROW = 8;    // first row of the Pair

// volatile keeps the compiler from seeing a constant g in the runtime variant (production reads g
// at run time).
static volatile int64_t runtime_g = G;

typedef double Quad __attribute__((vector_size(32)));
typedef double Pair __attribute__((vector_size(16)));

struct Runtime {
    static constexpr const char* NAME = "runtime";
    __attribute__((always_inline)) static inline void apply(int64_t g, const Corners<double>& c,
                                                            const double* y, double* out) {
        matvec_bilinear<0, double>(g, c, y, out);
    }
};

struct Unrolled {
    static constexpr const char* NAME = "unrolled";
    __attribute__((always_inline)) static inline void apply(int64_t g, const Corners<double>& c,
                                                            const double* y, double* out) {
        matvec_bilinear<G, double>(g, c, y, out);
    }
};

struct Local {
    static constexpr const char* NAME = "local";
    __attribute__((always_inline)) static inline void apply(int64_t, const Corners<double>& c,
                                                            const double* y, double* out) {
        const double* a00 = c.low;
        const double* a10 = c.low + c.along;
        const double* a01 = c.low + c.across;
        const double* a11 = a10 + c.across;
        const double w00 = (ONE - c.u) * (ONE - c.t), w10 = (ONE - c.u) * c.t;
        const double w01 = c.u * (ONE - c.t), w11 = c.u * c.t;
        double acc[G];
        for (int64_t i = 0; i < G; ++i) {
            acc[i] = ZERO;
        }
        for (int64_t j = 0; j < G; ++j) {
            const double y00 = w00 * y[j], y10 = w10 * y[j], y01 = w01 * y[j], y11 = w11 * y[j];
            for (int64_t i = 0; i < G; ++i) {
                const int64_t e = j * G + i;
                acc[i] += a00[e] * y00 + a10[e] * y10 + a01[e] * y01 + a11[e] * y11;
            }
        }
        for (int64_t i = 0; i < G; ++i) {
            out[i] = acc[i];
        }
    }
};

// A column of G = 10 rows in registers: rows 0-3, rows 4-7, rows 8-9.
struct Column {
    Quad first, second;
    Pair last;
};

static_assert(G == 10, "Column holds exactly 10 rows");

static inline Column load_column(const double* a) {
    Column v;
    std::memcpy(&v.first, a, sizeof v.first);
    std::memcpy(&v.second, a + SECOND_QUAD, sizeof v.second);
    std::memcpy(&v.last, a + PAIR_ROW, sizeof v.last);
    return v;
}

static inline void store_column(const Column& v, double* out) {
    std::memcpy(out, &v.first, sizeof v.first);
    std::memcpy(out + SECOND_QUAD, &v.second, sizeof v.second);
    std::memcpy(out + PAIR_ROW, &v.last, sizeof v.last);
}

struct Vector {
    static constexpr const char* NAME = "vector";
    __attribute__((always_inline)) static inline void apply(int64_t, const Corners<double>& c,
                                                            const double* y, double* out) {
        const double* a00 = c.low;
        const double* a10 = c.low + c.along;
        const double* a01 = c.low + c.across;
        const double* a11 = a10 + c.across;
        const double w00 = (ONE - c.u) * (ONE - c.t), w10 = (ONE - c.u) * c.t;
        const double w01 = c.u * (ONE - c.t), w11 = c.u * c.t;
        Column o = {Quad{}, Quad{}, Pair{}};
        for (int64_t j = 0; j < G; ++j) {
            const double y00 = w00 * y[j], y10 = w10 * y[j], y01 = w01 * y[j], y11 = w11 * y[j];
            const Column b00 = load_column(a00 + j * G), b10 = load_column(a10 + j * G);
            const Column b01 = load_column(a01 + j * G), b11 = load_column(a11 + j * G);
            o.first += b00.first * y00 + b10.first * y10 + b01.first * y01 + b11.first * y11;
            o.second += b00.second * y00 + b10.second * y10 + b01.second * y01 + b11.second * y11;
            o.last += b00.last * y00 + b10.last * y10 + b01.last * y01 + b11.last * y11;
        }
        store_column(o, out);
    }
};

// A column of G rows in PAIRS registers of two rows.
struct PairColumn {
    Pair rows[PAIRS];
};

static inline PairColumn load_pairs(const double* a) {
    PairColumn v;
    std::memcpy(v.rows, a, sizeof v.rows);
    return v;
}

struct Pairs {
    static constexpr const char* NAME = "pairs";
    __attribute__((always_inline)) static inline void apply(int64_t, const Corners<double>& c,
                                                            const double* y, double* out) {
        const double* a00 = c.low;
        const double* a10 = c.low + c.along;
        const double* a01 = c.low + c.across;
        const double* a11 = a10 + c.across;
        const double w00 = (ONE - c.u) * (ONE - c.t), w10 = (ONE - c.u) * c.t;
        const double w01 = c.u * (ONE - c.t), w11 = c.u * c.t;
        PairColumn o = {};
        for (int64_t j = 0; j < G; ++j) {
            const double y00 = w00 * y[j], y10 = w10 * y[j], y01 = w01 * y[j], y11 = w11 * y[j];
            const PairColumn b00 = load_pairs(a00 + j * G), b10 = load_pairs(a10 + j * G);
            const PairColumn b01 = load_pairs(a01 + j * G), b11 = load_pairs(a11 + j * G);
            for (int r = 0; r < PAIRS; ++r) {
                o.rows[r] +=
                    b00.rows[r] * y00 + b10.rows[r] * y10 + b01.rows[r] * y01 + b11.rows[r] * y11;
            }
        }
        std::memcpy(out, o.rows, sizeof o.rows);
    }
};

enum class Pattern { Beam, Random };

struct Workload {
    int64_t side;
    std::vector<double> inverse, generator, input;
    std::vector<int32_t> block;
    std::vector<double> t, u;
};

std::vector<double> uniform_vector(std::mt19937_64& rng, int64_t n, double bound) {
    std::uniform_real_distribution<double> dist(-bound, bound);
    std::vector<double> v(n);
    for (double& x : v) {
        x = dist(rng);
    }
    return v;
}

// Node intensities: 0, then side - 1 log-spaced values from LOWEST_NODE to 1 inclusive.
std::vector<double> beam_nodes(int64_t side) {
    std::vector<double> nodes(side, ZERO);
    const double step = std::log(ONE / LOWEST_NODE) / static_cast<double>(side - 2);
    for (int64_t n = 1; n < side; ++n) {
        nodes[n] = LOWEST_NODE * std::exp(step * static_cast<double>(n - 1));
    }
    nodes[side - 1] = ONE;
    return nodes;
}

double gaussian(double r2, double waist) {
    return std::exp(-GAUSSIAN_EXPONENT * r2 / (waist * waist));
}

void fill_beam(Workload& w) {
    const std::vector<double> nodes = beam_nodes(w.side);
    for (int64_t p = 0; p < PIXELS; ++p) {
        const double dx = static_cast<double>(p / WINDOW) - WINDOW * HALF;
        const double dy = static_cast<double>(p % WINDOW) - WINDOW * HALF;
        const double r2 = dx * dx + dy * dy;
        int32_t i, k;
        node_lookup(nodes.data(), w.side, gaussian(r2, FLUID_WAIST), i, w.t[p]);
        node_lookup(nodes.data(), w.side, gaussian(r2, DEFECT_WAIST), k, w.u[p]);
        w.block[p] = static_cast<int32_t>(i * w.side + k);
    }
}

void fill_random(Workload& w, std::mt19937_64& rng) {
    std::uniform_int_distribution<int64_t> node(0, w.side - 2);
    std::uniform_real_distribution<double> weight(ZERO, ONE);
    for (int64_t p = 0; p < PIXELS; ++p) {
        const int64_t i = node(rng), k = node(rng);
        w.block[p] = static_cast<int32_t>(i * w.side + k);
        w.t[p] = weight(rng);
        w.u[p] = weight(rng);
    }
}

Workload make_workload(Pattern pattern, int64_t side) {
    std::mt19937_64 rng(SEED);
    const int64_t table = side * side * BLOCK;
    Workload w{side,
               uniform_vector(rng, table, ONE / G),
               uniform_vector(rng, table, ONE / G),
               uniform_vector(rng, PIXELS * G, ONE),
               std::vector<int32_t>(PIXELS),
               std::vector<double>(PIXELS),
               std::vector<double>(PIXELS)};
    switch (pattern) {
    case Pattern::Beam:
        fill_beam(w);
        break;
    case Pattern::Random:
        fill_random(w, rng);
        break;
    }
    return w;
}

// One product of pixel p, out of line as production's precondition/pump: y and out are opaque.
template <class Kernel>
__attribute__((noinline)) void product(const Workload& w, const double* table, int64_t p, int64_t g,
                                       const double* y, double* out) {
    const Corners<double> c = {table + w.block[p] * BLOCK, w.side * BLOCK, BLOCK, w.t[p], w.u[p]};
    Kernel::apply(g, c, y, out);
}

// The two products pump_row does per pixel and class (slab_operator.cpp), ns per pixel.
template <class Kernel> double sweep(const Workload& w, int64_t g, double* output) {
    const auto start = std::chrono::steady_clock::now();
    double x[G], pumped[G]; // both on the stack, as pump_row's xv and pv: no alias with the tables
    for (int64_t p = 0; p < PIXELS; ++p) {
        product<Kernel>(w, w.inverse.data(), p, g, w.input.data() + p * G, x);
        product<Kernel>(w, w.generator.data(), p, g, x, pumped);
        std::copy(pumped, pumped + G, output + p * G);
    }
    const std::chrono::duration<double, std::nano> elapsed =
        std::chrono::steady_clock::now() - start;
    return elapsed.count() / static_cast<double>(PIXELS);
}

// out = A y entry by entry from interpolate(), the plain column-major loop.
void reference_product(const Corners<double>& c, const double* y, double* out) {
    for (int64_t i = 0; i < G; ++i) {
        out[i] = ZERO;
    }
    for (int64_t j = 0; j < G; ++j) {
        for (int64_t i = 0; i < G; ++i) {
            out[i] += interpolate(c, j * G + i) * y[j];
        }
    }
}

// The independent reference of every variant, untimed.
void reference_sweep(const Workload& w, double* output) {
    double x[G];
    for (int64_t p = 0; p < PIXELS; ++p) {
        const Corners<double> inverse = {w.inverse.data() + w.block[p] * BLOCK, w.side * BLOCK,
                                         BLOCK, w.t[p], w.u[p]};
        const Corners<double> generator = {w.generator.data() + w.block[p] * BLOCK, w.side * BLOCK,
                                           BLOCK, w.t[p], w.u[p]};
        reference_product(inverse, w.input.data() + p * G, x);
        reference_product(generator, x, output + p * G);
    }
}

struct Variant {
    const char* name;
    double (*run)(const Workload&, int64_t, double*);
};

const Variant VARIANTS[VARIANT_COUNT] = {{Runtime::NAME, sweep<Runtime>},
                                         {Unrolled::NAME, sweep<Unrolled>},
                                         {Local::NAME, sweep<Local>},
                                         {Vector::NAME, sweep<Vector>},
                                         {Pairs::NAME, sweep<Pairs>}};

double max_abs(const std::vector<double>& v) {
    double m = ZERO;
    for (double x : v) {
        if (std::isnan(x)) {
            return x;
        }
        m = std::max(m, std::fabs(x));
    }
    return m;
}

double max_difference(const std::vector<double>& a, const std::vector<double>& b) {
    double m = ZERO;
    for (size_t n = 0; n < a.size(); ++n) {
        const double d = std::fabs(a[n] - b[n]);
        if (std::isnan(d)) {
            return d;
        }
        m = std::max(m, d);
    }
    return m;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

const char* pattern_name(Pattern pattern) {
    switch (pattern) {
    case Pattern::Beam:
        return "beam";
    case Pattern::Random:
        return "random";
    }
    return "";
}

void print_header() {
#if defined(__AVX2__) && defined(__FMA__)
    const char* simd = "avx2";
#else
    const char* simd = "baseline";
#endif
    std::printf("{\"g\":%d,\"window\":%ld,\"rounds\":%d,\"simd\":\"%s\",\"compiler\":\"%s\"}\n", G,
                static_cast<long>(WINDOW), ROUNDS, simd, __VERSION__);
}

// Times every variant once per round, in table order; returns ns per pixel by variant and round.
std::vector<std::vector<double>> time_variants(const Workload& w, int64_t g,
                                               std::vector<std::vector<double>>& outputs) {
    std::vector<std::vector<double>> times(VARIANT_COUNT);
    for (int v = 0; v < VARIANT_COUNT; ++v) {
        VARIANTS[v].run(w, g, outputs[v].data());
    }
    for (int round = 0; round < ROUNDS; ++round) {
        for (int v = 0; v < VARIANT_COUNT; ++v) {
            times[v].push_back(VARIANTS[v].run(w, g, outputs[v].data()));
        }
    }
    return times;
}

// Prints one JSON line; returns whether the variant matches the reference within TOLERANCE.
bool report(Pattern pattern, int64_t side, int v, const std::vector<double>& times,
            const std::vector<std::vector<double>>& outputs, const std::vector<double>& reference) {
    const double ns_min = *std::min_element(times.begin(), times.end());
    const double difference = max_difference(outputs[v], reference);
    const double limit = TOLERANCE * max_abs(reference);
    const double table_bytes = TABLES * static_cast<double>(side * side * BLOCK) * BYTES_PER_DOUBLE;
    std::printf("{\"pattern\":\"%s\",\"side\":%ld,\"table_bytes\":%.0f,\"variant\":\"%s\","
                "\"ns_min\":%.4f,\"ns_median\":%.4f,\"gflops\":%.4f,\"max_difference\":%.3e}\n",
                pattern_name(pattern), static_cast<long>(side), table_bytes, VARIANTS[v].name,
                ns_min, median(times), FLOPS_PER_PIXEL / ns_min, difference);
    if (!(difference <= limit) || !(limit > ZERO)) {
        std::fprintf(stderr, "MISMATCH %s side %ld %s: %.3e > %.3e\n", pattern_name(pattern),
                     static_cast<long>(side), VARIANTS[v].name, difference, limit);
        return false;
    }
    return true;
}

bool run_configuration(Pattern pattern, int64_t side, int64_t g) {
    const Workload w = make_workload(pattern, side);
    std::vector<std::vector<double>> outputs(VARIANT_COUNT, std::vector<double>(PIXELS * G));
    const std::vector<std::vector<double>> times = time_variants(w, g, outputs);
    std::vector<double> reference(PIXELS * G);
    reference_sweep(w, reference.data());
    bool ok = true;
    for (int v = 0; v < VARIANT_COUNT; ++v) {
        ok = report(pattern, side, v, times[v], outputs, reference) && ok;
    }
    return ok;
}

int main() {
    const int64_t g = runtime_g;
    print_header();
    bool ok = true;
    for (Pattern pattern : {Pattern::Beam, Pattern::Random}) {
        for (int64_t side : TABLE_SIDES) {
            ok = run_configuration(pattern, side, g) && ok;
        }
    }
    return ok ? 0 : 1;
}
