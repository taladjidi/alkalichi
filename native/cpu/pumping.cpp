// Batched per-item stage of the structured elimination (pumping.h); the reference is
// alkalichi/elimination.py, _block_pumping and _readout_slope, whose notation this follows.
#include "pumping.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

#include "blocked.h"
#include "isa.h"
#include "pool.h"
#include "schur.h"

namespace {

// Items a thread takes at a time: consecutive nodes of one class share its factors in cache.
// 8568 items (two-beam docs table) give 1071 chunks for 16 threads.
constexpr int64_t ITEMS_PER_CHUNK = 8;
constexpr int RUN_ROWS = 8; // rows of a Run come in blocks of 8: two AVX2 registers, one cache line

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

// Rows [first, end) of a term that are nonzero, in some class, on the PANEL columns of a panel.
struct Run {
    int32_t term, first, end;
};

// Consecutive n_o x n_o matrices of the class factors, from offset at on: their nonzero runs per
// panel of columns. Ordered by line (elimination.fast_split), O couples through n and q within a
// line or across lines but not both: 39 % of their RUN_ROWS x PANEL blocks are nonzero at two
// lines, and a sum over the runs reads that much less.
struct Terms {
    int64_t at;
    std::vector<std::vector<Run>> runs;
};

// The runs of one term (at its offset) on the panel at column j, over every class.
void find_runs(const Layout& l, const double* factors, int64_t n_classes, int64_t at, int32_t term,
               int32_t j, std::vector<Run>& runs) {
    const int32_t n_o = l.n_o;
    const int32_t end = std::min(j + PANEL, n_o);
    std::vector<char> used((n_o + RUN_ROWS - 1) / RUN_ROWS, 0);
    for (int64_t c = 0; c < n_classes; ++c) {
        for (int32_t column = j; column < end; ++column) {
            const double* x = factors + c * l.size + at + int64_t{column} * n_o;
            for (int32_t i = 0; i < n_o; ++i) {
                used[i / RUN_ROWS] |= x[i] != 0.0;
            }
        }
    }
    for (int32_t b = 0; b < int32_t(used.size()); ++b) {
        const int32_t first = b * RUN_ROWS;
        const int32_t last = std::min(first + RUN_ROWS, n_o);
        if (used[b] && !runs.empty() && runs.back().term == term && runs.back().end == first) {
            runs.back().end = last;
        } else if (used[b]) {
            runs.push_back({term, first, last});
        }
    }
}

// The runs of count matrices from offset at on, on one panel of columns.
std::vector<Run> panel_runs(const Layout& l, const double* factors, int64_t n_classes, int64_t at,
                            int32_t count, int32_t panel) {
    std::vector<Run> runs;
    for (int32_t t = 0; t < count; ++t) {
        find_runs(l, factors, n_classes, at + int64_t{t} * l.n_o * l.n_o, t, panel * PANEL, runs);
    }
    return runs;
}

// The Terms of count matrices from offset at on.
Terms find_terms(const Layout& l, const double* factors, int64_t n_classes, int64_t at,
                 int32_t count, int32_t n_threads) {
    Terms terms{at, std::vector<std::vector<Run>>((l.n_o + PANEL - 1) / PANEL)};
    parallel_for(terms.runs.size(), n_threads, 1, [&](int64_t panel, int32_t) {
        terms.runs[panel] = panel_runs(l, factors, n_classes, at, count, int32_t(panel));
    });
    return terms;
}

// Everything the items of a call share.
struct Problem {
    const Layout l;
    const double* rows_o;
    const Terms d_oo, n, q;
};

// One thread's scratch, sliced from one allocation. s is the bordered matrix of assemble(), with
// y, h and a_bu its borders and corner; kt is K^T, bordered by the transposes of the generator and
// of the rows.
struct Work {
    std::vector<double> data;
    std::vector<int> piv, kpiv;
    BlockedLu s_lu, k_lu;
    int64_t lds; // leading dimension of s: n_o + k
    double *s, *s_inverse, *y, *h, *a_bu, *kt, *k_inverse, *generator, *rows, *kk, *e, *dy, *slice,
        *vx, *ro, *b, *dq, *quad, *minus_quad, *dquad, *minus_rabi, *eig, *wr, *wi, *scratch;

    explicit Work(const Layout& l) : piv(l.n_o), kpiv(l.k), lds(l.n_o + l.k) {
        const std::size_t n_o = l.n_o;
        const std::size_t k = l.k;
        const std::size_t n_rows = l.n_rows;
        const std::size_t n_pairs = l.n_pairs;
        const std::size_t n_lines = l.n_lines;
        const auto slices = {
            Slice{&s, std::size_t(lds * lds)},
            Slice{&s_inverse, std::size_t(blocked_lu_inverse_size(l.n_o))},
            Slice{&kt, k * (2 * k + n_rows)},
            Slice{&k_inverse, std::size_t(blocked_lu_inverse_size(l.k))},
            Slice{&kk, k * k},
            Slice{&e, n_o * k},
            Slice{&dy, n_o * k},
            Slice{&slice, n_o * PANEL},
            Slice{&vx, k * n_o},
            Slice{&ro, n_rows * n_o},
            Slice{&b, n_rows * k},
            Slice{&dq, 2 * k},
            Slice{&quad, n_pairs},
            Slice{&minus_quad, n_pairs},
            Slice{&dquad, n_pairs},
            Slice{&minus_rabi, n_lines},
            Slice{&eig, k * k},
            Slice{&wr, k},
            Slice{&wi, k},
            Slice{&scratch, SCRATCH_PER_ORDER * k},
        };
        std::size_t size = 0;
        for (const Slice& part : slices) {
            size += part.size;
        }
        data.resize(size);
        double* p = data.data();
        for (const Slice& part : slices) {
            *part.start = p;
            p += part.size;
        }
        y = s + n_o * lds;
        h = s + n_o;
        a_bu = y + n_o;
        generator = kt + k * k;
        rows = generator + k * k;
        s_lu = {l.n_o, s, lds, piv.data(), s_inverse};
        k_lu = {l.k, kt, l.k, kpiv.data(), k_inverse};
    }

  private:
    struct Slice {
        double** start;
        std::size_t size;
    };
};

// out = in - sum_t weight[t] terms[t] on m x n matrices, terms contiguous m x n every m n doubles;
// in (leading dimension m) nullptr for 0.
void subtract_sum(int m, int n, int32_t n_terms, const double* weight, const double* terms,
                  const double* in, double* out, int64_t ldout) {
    for (int j = 0; j < n; ++j) {
        subtract_product(m, 1, n_terms, terms + int64_t{j} * m, int64_t{m} * n, weight, n_terms,
                         in == nullptr ? in : in + int64_t{j} * m, m, out + j * ldout, ldout);
    }
}

// out += sum_t weight[t] terms[t] on the columns of a panel; f the class factors.
void add_panel(const Layout& l, const Terms& terms, const double* f, const double* weight,
               int32_t panel, double* out, int64_t ldout) {
    const int64_t n_o = l.n_o;
    const int32_t first = panel * PANEL;
    const int32_t width = std::min(PANEL, l.n_o - first);
    for (const Run& run : terms.runs[panel]) {
        const double* x = f + terms.at + (run.term * n_o + first) * n_o;
        const double scale = weight[run.term];
        for (int32_t j = 0; j < width; ++j) {
            for (int32_t i = run.first; i < run.end; ++i) {
                out[i + j * ldout] += scale * x[i + j * n_o];
            }
        }
    }
}

// out -= (sum_t weight[t] terms[t]) y, a panel at a time so that the sum stays in L1; out n_o x k.
void subtract_terms_product(const Layout& l, const Terms& terms, const double* f,
                            const double* weight, const Work& w, double* out) {
    const int32_t n_o = l.n_o;
    for (int32_t panel = 0; panel < int32_t(terms.runs.size()); ++panel) {
        const int32_t j = panel * PANEL;
        std::fill(w.slice, w.slice + n_o * PANEL, 0.0);
        add_panel(l, terms, f, weight, panel, w.slice, n_o);
        subtract_product(n_o, l.k, std::min(PANEL, n_o - j), w.slice, n_o, w.y + j, w.lds, out, n_o,
                         out, n_o);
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

// out = the transpose of the m x n matrix a.
void transpose(int m, int n, const double* a, int64_t lda, double* out) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            out[j + i * n] = a[i + j * lda];
        }
    }
}

// Replaces the rows of line (Re and Im) in w.rows by their slope d/dOmega_line at Omega_line = 0
// (elimination._readout_slope): dq K^-1 with dq = rex[line, line] y - rows_o'[line] dy.
void readout_slope(const Problem& p, const double* f, const double* rabi, int32_t line, bool plain,
                   Work& w) {
    const Layout& l = p.l;
    const int32_t n_o = l.n_o;
    const int64_t ok = int64_t{n_o} * l.k;
    pair_products(l.n_lines, rabi, line, w.dquad);
    const double* g = f + l.g + line * ok;
    std::transform(g, g + ok, w.dy, std::negate<>()); // dy with the opposite sign
    subtract_terms_product(l, p.n, f, w.dquad, w, w.dy);
    blocked_forward(w.s_lu, l.k, w.dy, n_o);
    blocked_backward(w.s_lu, l.k, w.dy, n_o);
    const double* rex = f + l.rex + int64_t{line} * l.n_rows * n_o;
    for (int32_t part = 0; part < 2; ++part) {
        const int32_t r = line + part * (l.n_lines + 1);
        for (int32_t i = 0; i < l.k; ++i) {
            double dq = 0.0;
            for (int32_t o = 0; o < n_o; ++o) {
                dq += rex[r + o * l.n_rows] * w.y[o + i * w.lds] +
                      w.ro[r + o * l.n_rows] * w.dy[o + i * n_o];
            }
            w.dq[i + part * l.k] = dq;
        }
    }
    if (!plain) {
        blocked_forward(w.k_lu, 2, w.dq, l.k);
        blocked_backward(w.k_lu, 2, w.dq, l.k);
    }
    std::copy(w.dq, w.dq + l.k, w.rows + line * l.k);
    std::copy(w.dq + l.k, w.dq + 2 * l.k, w.rows + (line + l.n_lines + 1) * l.k);
}

// The bordered matrix [[S_O, sum_l Omega_l g_l], [sum_l Omega_l h_l, a_bu]] of an item in w.s,
// S_O = d_oo - sum_p Omega_a Omega_b n_p.
void assemble(const Problem& p, const double* f, const Work& w) {
    const Layout& l = p.l;
    const double one = 1.0;
    for (int32_t panel = 0; panel < int32_t(p.n.runs.size()); ++panel) {
        double* columns = w.s + panel * PANEL * w.lds;
        const int32_t width = std::min(PANEL, l.n_o - panel * PANEL);
        for (int32_t j = 0; j < width; ++j) {
            std::fill(columns + j * w.lds, columns + j * w.lds + l.n_o, 0.0);
        }
        add_panel(l, p.d_oo, f, &one, panel, columns, w.lds);
        add_panel(l, p.n, f, w.minus_quad, panel, columns, w.lds);
    }
    subtract_sum(l.n_o, l.k, l.n_lines, w.minus_rabi, f + l.g, nullptr, w.y, w.lds);
    subtract_sum(l.k, l.n_o, l.n_lines, w.minus_rabi, f + l.h, nullptr, w.h, w.lds);
    for (int32_t j = 0; j < l.k; ++j) {
        const double* column = f + l.a_bu + int64_t{j} * l.k;
        std::copy(column, column + l.k, w.a_bu + j * w.lds);
    }
}

// The part of an item that K does not enter: y = S_O^-1 sum_l Omega_l g_l, the generator
// a_bu - h y (w.a_bu) and the rows rows_s - rows_o' y (w.b) of the plain Schur complement, rows_o'
// = rows_o - sum_l Omega_l rex_l. False on a zero pivot.
bool solve_optical(const Problem& p, const double* f, const double* rabi, Work& w) {
    const Layout& l = p.l;
    pair_products(l.n_lines, rabi, -1, w.quad);
    std::transform(w.quad, w.quad + l.n_pairs, w.minus_quad, std::negate<>());
    std::transform(rabi, rabi + l.n_lines, w.minus_rabi, std::negate<>());
    assemble(p, f, w);
    if (!blocked_factor(w.s_lu, l.n_o + l.k, l.n_o + l.k, w.s)) {
        return false;
    } else {
        blocked_backward(w.s_lu, l.k, w.y, w.lds);
        subtract_sum(l.n_rows, l.n_o, l.n_lines, rabi, f + l.rex, p.rows_o, w.ro, l.n_rows);
        subtract_product(l.n_rows, l.k, l.n_o, w.ro, l.n_rows, w.y, w.lds, f + l.rows_s, l.n_rows,
                         w.b, l.n_rows);
        return true;
    }
}

// K^T in w.kt, K = 1 + vu - vx y - w e with w = h S^-1 and e = zu - q y - y, the sums over lines
// and pairs weighted. The factored w.s holds h U^-1, so L^-1 P of S^-1 goes to e.
void build_k(const Problem& p, const double* f, Work& w) {
    const Layout& l = p.l;
    const int32_t n_o = l.n_o;
    const int32_t k = l.k;
    subtract_sum(n_o, k, l.n_lines, w.minus_rabi, f + l.zu, nullptr, w.e, n_o);
    for (int32_t j = 0; j < k; ++j) {
        for (int32_t i = 0; i < n_o; ++i) {
            w.e[i + j * n_o] -= w.y[i + j * w.lds];
        }
    }
    subtract_terms_product(l, p.q, f, w.quad, w, w.e);
    blocked_forward(w.s_lu, k, w.e, n_o);
    subtract_sum(k, n_o, l.n_lines, w.minus_rabi, f + l.vx, nullptr, w.vx, k);
    subtract_product(k, k, n_o, w.vx, k, w.y, w.lds, f + l.vu, k, w.kk, k);
    subtract_product(k, k, n_o, w.h, w.lds, w.e, n_o, w.kk, k, w.kk, k);
    for (int32_t i = 0; i < k; ++i) {
        w.kk[i + i * k] += 1.0;
    }
    transpose(k, k, w.kk, k, w.kt);
}

// Generator and rows (n_lines + 1 of Re and Im) of an item after solve_optical, times K^-1 unless
// plain; false on a zero pivot of K.
bool finish_item(const Problem& p, const double* f, const double* rabi, bool plain,
                 double* generator, std::complex<double>* rows, Work& w) {
    const Layout& l = p.l;
    const int32_t k = l.k;
    const int32_t im = (l.n_lines + 1) * k; // first entry of the Im rows
    transpose(k, k, w.a_bu, w.lds, w.generator);
    transpose(l.n_rows, k, w.b, l.n_rows, w.rows);
    if (!plain) {
        build_k(p, f, w);
        // K^T [generator^T, rows^T] = [(a_bu - h y)^T, (rows_s - rows_o' y)^T]
        if (!blocked_factor(w.k_lu, k, 2 * k + l.n_rows, w.kt)) {
            return false;
        } else {
            blocked_backward(w.k_lu, k + l.n_rows, w.generator, k);
        }
    }
    for (int32_t line = 0; line < l.n_lines; ++line) {
        if (rabi[line] > 0.0) {
            for (int32_t i = line * k; i < (line + 1) * k; ++i) {
                w.rows[i] /= rabi[line];
                w.rows[i + im] /= rabi[line];
            }
        } else {
            readout_slope(p, f, rabi, line, plain, w);
        }
    }
    std::copy(w.generator, w.generator + k * k, generator);
    for (int32_t i = 0; i < im; ++i) {
        rows[i] = {w.rows[i], w.rows[i + im]};
    }
    return true;
}

// Largest real part of the eigenvalues of the k x k generator (row-major: its transpose has the
// same eigenvalues); +infinity if it is not finite or the QR iteration does not converge.
double growth_rate(int32_t k, const double* generator, Work& w) {
    const std::size_t kk = std::size_t(k) * k;
    constexpr double INF = std::numeric_limits<double>::infinity();
    if (!std::all_of(generator, generator + kk, [](double x) { return std::isfinite(x); })) {
        return INF;
    } else {
        std::copy(generator, generator + kk, w.eig);
        hessenberg_reduce(k, w.eig, 0, nullptr, w.scratch);
        const int info = schur_reduce(k, w.eig, w.wr, w.wi, 0, nullptr);
        return info != 0 ? INF : *std::max_element(w.wr, w.wr + k);
    }
}

// Everything pumping_nodes needs to compute one item.
struct PumpingJob {
    const Problem& p;
    const PumpingShape& shape;
    const double* factors;
    const double* rabi;
    const int32_t* mode;
    double growth_limit;
    double* generator;
    std::complex<double>* rows;
    double* growth;
    std::vector<Work>& work;
    std::atomic<int64_t>& failed;

    // One item (class-outermost index): its outputs, or the smallest failed item recorded.
    void operator()(int64_t item, int32_t thread) const {
        const int64_t kk = int64_t{shape.k} * shape.k;
        const int64_t rk = int64_t{shape.n_lines + 1} * shape.k;
        const int64_t c = item / shape.n_nodes;
        const int64_t node = item % shape.n_nodes;
        const int64_t out = node * shape.n_classes + c;
        double* g = generator + out * kk;
        std::complex<double>* r = rows + out * rk;
        const auto wanted = static_cast<PumpingMode>(mode[out]);
        if (wanted == PumpingMode::Skip) {
            std::fill(g, g + kk, 0.0);
            std::fill(r, r + rk, 0.0);
            growth[out] = -std::numeric_limits<double>::infinity();
        } else if (!compute(factors + c * p.l.size, rabi + node * shape.n_lines,
                            wanted == PumpingMode::Plain, g, r, growth[out], work[thread])) {
            // keep the smallest failed item, whichever thread finds it first
            int64_t seen = failed.load();
            while ((seen < 0 || item < seen) && !failed.compare_exchange_weak(seen, item)) {
            }
        }
    }

    // The item with class factors f at the Rabi frequencies omega; false on a zero pivot.
    bool compute(const double* f, const double* omega, bool plain, double* g,
                 std::complex<double>* r, double& rate, Work& w) const {
        if (!solve_optical(p, f, omega, w) || !finish_item(p, f, omega, plain, g, r, w)) {
            return false;
        }
        rate = growth_rate(shape.k, g, w);
        if (!plain && rate > growth_limit) {
            finish_item(p, f, omega, true, g, r, w); // K = 1 has no pivot to fail on
            rate = growth_rate(shape.k, g, w);
        }
        return true;
    }
};

#if defined(AK_HAVE_AVX2)
// PumpingJob's items compiled for AVX2 and FMA. GCC's flatten inlines them and the blocked.h
// kernels into this clone, so their loops take 256-bit registers and fused multiply-adds; Clang
// inlines only the direct call, so there the kernels keep the baseline instructions.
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
                      const double* rabi, const int32_t* mode, double growth_limit,
                      double* generator, std::complex<double>* rows, double* growth,
                      int32_t n_threads) {
    const Layout l(shape.n_o, shape.k, shape.n_lines);
    const int64_t n_items = shape.n_classes * shape.n_nodes;
    const int32_t n_work = std::max(1, n_threads);
    const Problem problem{l, rows_o, find_terms(l, factors, shape.n_classes, l.d_oo, 1, n_work),
                          find_terms(l, factors, shape.n_classes, l.n, l.n_pairs, n_work),
                          find_terms(l, factors, shape.n_classes, l.q, l.n_pairs, n_work)};
    std::vector<Work> work;
    work.reserve(n_work);
    for (int32_t t = 0; t < n_work; ++t) {
        work.emplace_back(l);
    }
    std::atomic<int64_t> failed{-1};
    const PumpingJob job{problem,   shape, factors, rabi, mode,  growth_limit,
                         generator, rows,  growth,  work, failed};
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        parallel_for(n_items, n_work, ITEMS_PER_CHUNK, PumpingJobAvx2{job});
        return failed.load();
    }
#endif
    parallel_for(n_items, n_work, ITEMS_PER_CHUNK, job);
    return failed.load();
}
