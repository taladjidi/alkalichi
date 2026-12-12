// Batched per-item stage of the structured elimination (pumping.h); the reference is
// alkalichi/elimination.py, _block_pumping and _readout_slope, whose notation this follows.
#include "pumping.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "isa.h"
#include "pool.h"
#include "small.h"

namespace {

// Items a thread takes at a time: consecutive nodes of one class share its factors in cache.
// 8568 items (two-beam docs table) give 1071 chunks for 16 threads.
constexpr int64_t ITEMS_PER_CHUNK = 8;

// Offsets of one class's fields in the packed factors (pumping_factor_size).
struct Layout {
    int32_t n_o, k, n_lines, n_pairs, n_rows;
    int64_t d_oo, n, q, g, h, a_bu, vu, vx, zu, rows_s, rex, size;

    Layout(int32_t n_o_, int32_t k_, int32_t n_lines_)
        : n_o(n_o_), k(k_), n_lines(n_lines_), n_pairs(n_lines_ * (n_lines_ + 1) / 2),
          n_rows(2 * (n_lines_ + 1)) {
        const int64_t oo = int64_t{n_o} * n_o;
        const int64_t ok = int64_t{n_o} * k;
        d_oo = 0;
        n = d_oo + oo;
        q = n + n_pairs * oo;
        g = q + n_pairs * oo;
        h = g + n_lines * ok;
        a_bu = h + n_lines * ok;
        vu = a_bu + int64_t{k} * k;
        vx = vu + int64_t{k} * k;
        zu = vx + n_lines * ok;
        rows_s = zu + n_lines * ok;
        rex = rows_s + int64_t{n_rows} * k;
        size = rex + int64_t{n_lines} * n_rows * n_o;
    }
};

// One thread's scratch, sliced from one allocation.
struct Work {
    std::vector<double> data;
    std::vector<int> piv, kpiv;
    double *s, *tmp, *y, *e, *zu, *dy, *h, *w, *vx, *ro, *a1, *a2, *b, *kk, *m, *t1, *t2, *dq,
        *quad, *dquad, *eig, *wr, *wi, *lapack;

    explicit Work(const Layout& l) : piv(l.n_o), kpiv(l.k) {
        const std::size_t oo = std::size_t(l.n_o) * l.n_o;
        const std::size_t ok = std::size_t(l.n_o) * l.k;
        const std::size_t ro_size = std::size_t(l.n_rows) * l.n_o;
        const std::size_t rk = std::size_t(l.n_rows) * l.k;
        const std::size_t kk_size = std::size_t(l.k) * l.k;
        data.resize(2 * oo + 7 * ok + ro_size + 3 * rk + 4 * kk_size + l.k + 2 * l.n_pairs +
                    kk_size + 2 * l.k + std::size_t(LAPACK_WORK_PER_RANK) * l.k);
        double* p = data.data();
        auto take = [&p](std::size_t count) {
            double* slice = p;
            p += count;
            return slice;
        };
        s = take(oo);
        tmp = take(oo);
        y = take(ok);
        e = take(ok);
        zu = take(ok);
        dy = take(ok);
        h = take(ok);
        w = take(ok);
        vx = take(ok);
        ro = take(ro_size);
        a1 = take(rk);
        a2 = take(rk);
        b = take(rk);
        kk = take(kk_size);
        m = take(kk_size);
        t1 = take(kk_size);
        t2 = take(kk_size);
        dq = take(l.k);
        quad = take(l.n_pairs);
        dquad = take(l.n_pairs);
        eig = take(kk_size);
        wr = take(l.k);
        wi = take(l.k);
        lapack = take(std::size_t(LAPACK_WORK_PER_RANK) * l.k);
    }
};

// out = sum_t weight[t] terms[t].
void weighted_sum(std::size_t size, int32_t n_terms, const double* weight, const double* terms,
                  int64_t stride, double* out) {
    std::fill(out, out + size, 0.0);
    for (int32_t t = 0; t < n_terms; ++t) {
        const double c = weight[t];
        const double* term = terms + t * stride;
        for (std::size_t i = 0; i < size; ++i) {
            out[i] += c * term[i];
        }
    }
}

// Omega_a Omega_b per pair a <= b (elimination._quadratic), and its slope d/dOmega_line
// (elimination._quadratic_slope) when line >= 0.
void pair_products(int32_t n_lines, const double* rabi, int32_t line, double* out) {
    int32_t p = 0;
    for (int32_t a = 0; a < n_lines; ++a) {
        for (int32_t b = a; b < n_lines; ++b) {
            if (line < 0) {
                out[p] = rabi[a] * rabi[b];
            } else {
                out[p] = (a == line ? rabi[b] : 0.0) + (b == line ? rabi[a] : 0.0);
            }
            ++p;
        }
    }
}

// Replaces the readout rows of line (Re and Im) by their slope d/dOmega_line at Omega_line = 0
// (elimination._readout_slope): dq K^-1 with dq = rex[line, line] y - rows_o'[line] dy.
void readout_slope(const Layout& l, const double* f, const double* rabi, int32_t line, Work& w) {
    const int32_t n_o = l.n_o;
    const int64_t oo = int64_t{n_o} * n_o;
    const int64_t ok = int64_t{n_o} * l.k;
    pair_products(l.n_lines, rabi, line, w.dquad);
    weighted_sum(oo, l.n_pairs, w.dquad, f + l.n, oo, w.tmp);
    small_gemm(n_o, l.k, n_o, w.tmp, w.y, w.dy);
    const double* g = f + l.g + line * ok;
    for (int64_t i = 0; i < ok; ++i) {
        w.dy[i] += g[i];
    }
    small_getrs(n_o, l.k, w.s, w.piv.data(), w.dy);
    const double* rex = f + l.rex + int64_t{line} * l.n_rows * n_o;
    small_gemm(l.n_rows, l.k, n_o, rex, w.y, w.a1);
    small_gemm(l.n_rows, l.k, n_o, w.ro, w.dy, w.a2);
    for (const int32_t r : {line, line + l.n_lines + 1}) {
        for (int32_t i = 0; i < l.k; ++i) {
            w.dq[i] = w.a1[r + i * l.n_rows] - w.a2[r + i * l.n_rows];
        }
        small_getrs_t(l.k, 1, w.kk, w.kpiv.data(), w.dq);
        for (int32_t i = 0; i < l.k; ++i) {
            w.b[r + i * l.n_rows] = w.dq[i];
        }
    }
}

// K = 1 + vu - vx y + w (q y + y - zu), the sums over lines and pairs weighted; needs w.y, w.w,
// w.quad.
void build_k(const Layout& l, const double* f, const double* rabi, Work& w) {
    const int32_t n_o = l.n_o;
    const int32_t k = l.k;
    const int64_t oo = int64_t{n_o} * n_o;
    const int64_t ok = int64_t{n_o} * k;
    weighted_sum(ok, l.n_lines, rabi, f + l.vx, ok, w.vx);
    weighted_sum(ok, l.n_lines, rabi, f + l.zu, ok, w.zu);
    weighted_sum(oo, l.n_pairs, w.quad, f + l.q, oo, w.tmp);
    small_gemm(n_o, k, n_o, w.tmp, w.y, w.e);
    for (int64_t i = 0; i < ok; ++i) {
        w.e[i] += w.y[i] - w.zu[i];
    }
    small_gemm(k, k, n_o, w.vx, w.y, w.t1);
    small_gemm(k, k, n_o, w.w, w.e, w.t2);
    const double* vu = f + l.vu;
    for (int32_t i = 0; i < k * k; ++i) {
        w.kk[i] = vu[i] - w.t1[i] + w.t2[i];
    }
    for (int32_t i = 0; i < k; ++i) {
        w.kk[i + i * k] += 1.0;
    }
}

// kk = the k x k identity.
void identity(int32_t k, double* kk) {
    std::fill(kk, kk + std::size_t(k) * k, 0.0);
    for (int32_t i = 0; i < k; ++i) {
        kk[i + i * k] = 1.0;
    }
}

// One item: class factors f, Rabi frequencies rabi (n_lines), K = 1 if plain; false on a zero
// pivot.
bool pumping_item(const Layout& l, const double* f, const double* rows_o, const double* rabi,
                  double* generator, double* rows, bool plain, Work& w) {
    const int32_t n_o = l.n_o;
    const int32_t k = l.k;
    const int32_t n_rows = l.n_rows;
    const int64_t oo = int64_t{n_o} * n_o;
    const int64_t ok = int64_t{n_o} * k;
    // S_O = d_oo - sum_p Omega_a Omega_b n_p, factored
    pair_products(l.n_lines, rabi, -1, w.quad);
    std::copy(f + l.d_oo, f + l.d_oo + oo, w.s);
    for (int32_t p = 0; p < l.n_pairs; ++p) {
        const double c = w.quad[p];
        const double* np = f + l.n + p * oo;
        for (int64_t i = 0; i < oo; ++i) {
            w.s[i] -= c * np[i];
        }
    }
    if (small_getrf(n_o, w.s, w.piv.data()) != 0) {
        return false;
    } else {
        // y = S^-1 sum_l Omega_l g_l; w = h S^-1 with h = sum_l Omega_l h_l
        weighted_sum(ok, l.n_lines, rabi, f + l.g, ok, w.y);
        small_getrs(n_o, k, w.s, w.piv.data(), w.y);
        weighted_sum(ok, l.n_lines, rabi, f + l.h, ok, w.h);
        std::copy(w.h, w.h + ok, w.w);
        small_getrs_t(n_o, k, w.s, w.piv.data(), w.w);
    }
    if (plain) {
        identity(k, w.kk);
    } else {
        build_k(l, f, rabi, w);
    }
    if (small_getrf(k, w.kk, w.kpiv.data()) != 0) {
        return false;
    } else {
        // generator = (a_bu - h y) K^-1: solve K^T G^T = M^T
        small_gemm(k, k, n_o, w.h, w.y, w.t1);
        const double* a_bu = f + l.a_bu;
        for (int32_t i = 0; i < k * k; ++i) {
            w.m[i] = a_bu[i] - w.t1[i];
        }
        small_getrs_t(k, k, w.kk, w.kpiv.data(), w.m);
    }
    // rows = (rows_s - rows_o' y) K^-1, rows_o' = rows_o - sum_l Omega_l rex_l
    const int64_t ro_size = int64_t{n_rows} * n_o;
    weighted_sum(ro_size, l.n_lines, rabi, f + l.rex, ro_size, w.ro);
    for (int64_t i = 0; i < ro_size; ++i) {
        w.ro[i] = rows_o[i] - w.ro[i];
    }
    small_gemm(n_rows, k, n_o, w.ro, w.y, w.a1);
    const double* rows_s = f + l.rows_s;
    for (int32_t i = 0; i < n_rows * k; ++i) {
        w.b[i] = rows_s[i] - w.a1[i];
    }
    small_getrs_t(k, n_rows, w.kk, w.kpiv.data(), w.b);
    for (int32_t line = 0; line < l.n_lines; ++line) {
        if (rabi[line] > 0.0) {
            for (const int32_t r : {line, line + l.n_lines + 1}) {
                for (int32_t i = 0; i < k; ++i) {
                    w.b[r + i * n_rows] /= rabi[line];
                }
            }
        } else {
            readout_slope(l, f, rabi, line, w);
        }
    }
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t j = 0; j < k; ++j) {
            generator[i * k + j] = w.m[i + j * k];
        }
    }
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t i = 0; i < k; ++i) {
            rows[r * k + i] = w.b[r + i * n_rows];
        }
    }
    return true;
}

// Largest real part of the eigenvalues of the k x k generator (row-major: its transpose has the
// same eigenvalues), dgeev; +infinity if it is not finite or dgeev does not converge.
double growth_rate(const ak_lapack& lap, int32_t k, const double* generator, Work& w) {
    const std::size_t kk = std::size_t(k) * k;
    constexpr double INF = std::numeric_limits<double>::infinity();
    if (!std::all_of(generator, generator + kk, [](double x) { return std::isfinite(x); })) {
        return INF;
    } else {
        std::copy(generator, generator + kk, w.eig);
        const int lwork = LAPACK_WORK_PER_RANK * k;
        int info = 0;
        lap.dgeev("N", "N", &k, w.eig, &k, w.wr, w.wi, nullptr, &FORTRAN_ONE, nullptr, &FORTRAN_ONE,
                  w.lapack, &lwork, &info);
        return info != 0 ? INF : *std::max_element(w.wr, w.wr + k);
    }
}

// Everything pumping_nodes needs to compute one item.
struct PumpingJob {
    const Layout& l;
    const PumpingShape& shape;
    const double* factors;
    const double* rows_o;
    const double* rabi;
    const int32_t* mode;
    double* generator;
    double* rows;
    double* growth;
    const ak_lapack& lap;
    std::vector<Work>& work;
    std::atomic<int64_t>& failed;

    // One item (class-outermost index): its outputs, or the smallest failed item recorded.
    void operator()(int64_t item, int32_t thread) const {
        const int64_t kk = int64_t{l.k} * l.k;
        const int64_t rk = int64_t{l.n_rows} * l.k;
        const int64_t c = item / shape.n_nodes;
        const int64_t node = item % shape.n_nodes;
        const int64_t out = node * shape.n_classes + c;
        double* g = generator + out * kk;
        double* r = rows + out * rk;
        switch (static_cast<PumpingMode>(mode[out])) {
        case PumpingMode::Skip:
            std::fill(g, g + kk, 0.0);
            std::fill(r, r + rk, 0.0);
            growth[out] = -std::numeric_limits<double>::infinity();
            break;
        case PumpingMode::Corrected:
            compute(c, node, out, false, thread);
            break;
        case PumpingMode::Plain:
            compute(c, node, out, true, thread);
            break;
        }
    }

    void compute(int64_t c, int64_t node, int64_t out, bool plain, int32_t thread) const {
        const int64_t kk = int64_t{l.k} * l.k;
        const int64_t rk = int64_t{l.n_rows} * l.k;
        double* g = generator + out * kk;
        if (pumping_item(l, factors + c * l.size, rows_o, rabi + node * l.n_lines, g,
                         rows + out * rk, plain, work[thread])) {
            growth[out] = growth_rate(lap, l.k, g, work[thread]);
        } else {
            // keep the smallest failed item, whichever thread finds it first
            const int64_t item = c * shape.n_nodes + node;
            int64_t seen = failed.load();
            while ((seen < 0 || item < seen) && !failed.compare_exchange_weak(seen, item)) {
            }
        }
    }
};

#if defined(AK_HAVE_AVX2)
// PumpingJob's items compiled for AVX2 and FMA: flatten inlines pumping_item and the small.h
// kernels into this clone, so their loops take 256-bit registers and fused multiply-adds.
struct PumpingJobAvx2 {
    const PumpingJob& job;

    __attribute__((target("avx2,fma"), flatten)) void operator()(int64_t item,
                                                                 int32_t thread) const {
        job(item, thread);
    }
};
#endif

} // namespace

int64_t pumping_factor_size(int32_t n_o, int32_t k, int32_t n_lines) {
    return Layout(n_o, k, n_lines).size;
}

int64_t pumping_nodes(const PumpingShape& shape, const double* factors, const double* rows_o,
                      const double* rabi, const int32_t* mode, double* generator, double* rows,
                      double* growth, const ak_lapack& lap, int32_t n_threads) {
    const Layout l(shape.n_o, shape.k, shape.n_lines);
    const int64_t n_items = shape.n_classes * shape.n_nodes;
    const int32_t n_work = std::max(1, n_threads);
    std::vector<Work> work;
    work.reserve(n_work);
    for (int32_t t = 0; t < n_work; ++t) {
        work.emplace_back(l);
    }
    std::atomic<int64_t> failed{-1};
    const PumpingJob job{l,         shape, factors, rows_o, rabi, mode,
                         generator, rows,  growth,  lap,    work, failed};
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        parallel_for(n_items, n_work, ITEMS_PER_CHUNK, PumpingJobAvx2{job});
        return failed.load();
    }
#endif
    parallel_for(n_items, n_work, ITEMS_PER_CHUNK, job);
    return failed.load();
}
