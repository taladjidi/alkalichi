// Pixel work of the tier-2 plane slab (slab_operator.h): g x g products per packed pixel, the
// interpolated tables of the window, and the chi readout. The kernels are templated on the number
// of ground states so the compiler unrolls and vectorises the column-major products at g = 8 and
// g = 5 (G = 0: any g, a run-time loop).
#include "slab_operator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "pool.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t G5 = 5; // ground states of the vector kernels below (g of the Rb D lines)

// Two doubles in one 128-bit register (GNU vector extension, clang and gcc: NEON on arm64, SSE2 on
// x86_64): a g = 5 column is lo (rows 0-1), mid (rows 2-3) and hi (row 4), so the column-major
// products below take 2 vector and 1 scalar multiply-adds per column where the scalar loops of
// slab_pixel.h are not vectorised by the compiler (measured 1.31x on the pixel work, notes L5).
typedef double Pair __attribute__((vector_size(16)));

struct Column5 {
    Pair lo, mid;
    double hi;
};

Pair load_pair(const double* p) {
    Pair v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

Column5 column5(const double* a, int64_t j) {
    return {load_pair(a + G5 * j), load_pair(a + G5 * j + 2), a[G5 * j + 4]};
}

void store5(const Column5& v, double* out) {
    std::memcpy(out, &v.lo, sizeof v.lo);
    std::memcpy(out + 2, &v.mid, sizeof v.mid);
    out[4] = v.hi;
}

// out = A y, A a column-major 5 x 5 block (matvec<5> of slab_pixel.h).
void matvec5(const double* a, const double* y, double* out) {
    Column5 o = column5(a, 0);
    o = {o.lo * y[0], o.mid * y[0], o.hi * y[0]};
    for (int64_t j = 1; j < G5; ++j) {
        const Column5 c = column5(a, j);
        o = {o.lo + c.lo * y[j], o.mid + c.mid * y[j], o.hi + c.hi * y[j]};
    }
    store5(o, out);
}

// out = ((1 - t) A0 + t A1) y, A0 and A1 consecutive 5 x 5 blocks (matvec_between<5>).
void matvec_between5(const double* a0, double t, const double* y, double* out) {
    Column5 o = {Pair{0.0, 0.0}, Pair{0.0, 0.0}, 0.0};
    for (int64_t j = 0; j < G5; ++j) {
        const double y0 = (1.0 - t) * y[j], y1 = t * y[j];
        const Column5 c0 = column5(a0, j), c1 = column5(a0 + G5 * G5, j);
        o = {o.lo + c0.lo * y0 + c1.lo * y1, o.mid + c0.mid * y0 + c1.mid * y1,
             o.hi + c0.hi * y0 + c1.hi * y1};
    }
    store5(o, out);
}

// out = A y, A a pixel's weighted 5 x 5 blocks (matvec_terms<5>): per term, matvec_between5's
// products, so that one term is matvec_between5 at (1 - t, t).
void matvec_terms5(const Weighted<double>& c, const double* y, double* out) {
    Column5 o = {Pair{0.0, 0.0}, Pair{0.0, 0.0}, 0.0};
    for (int64_t k = 0; k < c.n; ++k) {
        const double* a0 = c.low + k * c.across;
        const double* a1 = a0 + c.along;
        const double w0 = c.weight[2 * k * c.stride], w1 = c.weight[(2 * k + 1) * c.stride];
        for (int64_t j = 0; j < G5; ++j) {
            const double y0 = w0 * y[j], y1 = w1 * y[j];
            const Column5 c0 = column5(a0, j), c1 = column5(a1, j);
            o = {o.lo + c0.lo * y0 + c1.lo * y1, o.mid + c0.mid * y0 + c1.mid * y1,
                 o.hi + c0.hi * y0 + c1.hi * y1};
        }
    }
    store5(o, out);
}

// matvec_corners by pairs pays on arm64 alone: 9.8 against 16.4 ns a pixel on an M3 Max, 28.8
// against 26.2 at the x86-64 baseline (Ryzen 3 4100, gcc), one thread, 2026-12-26.
#if defined(__aarch64__)
constexpr bool CORNER_PAIRS = true;
#else
constexpr bool CORNER_PAIRS = false;
#endif

// out = A y, A the pixel's interpolated 5 x 5 block (matvec_corners<5>).
[[maybe_unused]] void matvec_corners5(const Corners<double>& c, const double* y, double* out) {
    const double *a0 = c.block[0], *a1 = c.block[1], *a2 = c.block[2], *a3 = c.block[3];
    const double w0 = c.weight[0], w1 = c.weight[1], w2 = c.weight[2], w3 = c.weight[3];
    Column5 o = {Pair{0.0, 0.0}, Pair{0.0, 0.0}, 0.0};
    for (int64_t j = 0; j < G5; ++j) {
        const double y0 = w0 * y[j], y1 = w1 * y[j], y2 = w2 * y[j], y3 = w3 * y[j];
        const Column5 p = column5(a0, j), q = column5(a1, j), r = column5(a2, j),
                      s = column5(a3, j);
        o = {o.lo + p.lo * y0 + q.lo * y1 + r.lo * y2 + s.lo * y3,
             o.mid + p.mid * y0 + q.mid * y1 + r.mid * y2 + s.mid * y3,
             o.hi + p.hi * y0 + q.hi * y1 + r.hi * y2 + s.hi * y3};
    }
    store5(o, out);
}

// matvec_terms, by matvec_terms5 at g = 5.
template <int G>
void product_terms(int64_t g, const Weighted<double>& c, const double* y, double* out) {
    if constexpr (G == G5) {
        matvec_terms5(c, y, out);
    } else {
        matvec_terms<G>(g, c, y, out);
    }
}

// Box columns [start, end) of row x that are on the window and the mask segment.
struct Run {
    int64_t start, end;
};

Run window_run(const Slab& s, int64_t x) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t wx = x - s.offset_x;
    if (wx < 0 || wx >= s.window_x) {
        return {span.start, span.start};
    }
    return {std::clamp(s.offset_y, span.start, span.end),
            std::clamp(s.offset_y + s.window_y, span.start, span.end)};
}

// Window index of box pixel (x, j) inside window_run(x).
int64_t window_index(const Slab& s, int64_t x, int64_t j) {
    return (x - s.offset_x) * s.window_y + j - s.offset_y;
}

// The four nodes of window pixel w of a slab of two intensity axes or of listed nodes on a class
// table of `size` entries per node.
Corners<double> corners(const Slab& s, const double* table, int64_t size, int64_t w) {
    if (s.listed) {
        return listed(table, size, s.node_index.data() + CORNERS * w,
                      s.defect_weight.data() + CORNERS * w);
    } else {
        return bilinear(table + s.node_index[w] * size, s.n_defect * size, size, s.node_weight[w],
                        s.defect_weight[w]);
    }
}

// The terms of window pixel w of a slab of AK_DEFECT_WEIGHTS on a class table of `size` entries per
// node and term (Weighted): the first n, all K or the n_base bases (M).
Weighted<double> pixel_terms(const Slab& s, const double* table, int64_t size, int64_t w,
                             int64_t n) {
    return {table + s.node_index[w] * size, s.n_defect * size,      size, n,
            s.defect_weight.data() + w,     s.window_x * s.window_y};
}

// values = the components of packed pixel p of y, `stride` entries apart, widened to double.
template <int G, class Y>
void gather(const Slab& s, const Y* y, int64_t stride, int64_t p, double* values) {
    for (int64_t c = 0; c < width<G>(s.n_ground); ++c) {
        values[c] = static_cast<double>(y[c * stride + p]);
    }
}

// out = A in at window pixel w, A the node blocks `table` (interpolated over `terms` terms) or the
// block `outside` off the window (w < 0).
template <int G>
AK_INLINE void apply_pixel(const Slab& s, const double* table, int64_t terms, const double* outside,
                           int64_t w, const double* in, double* out) {
    const int64_t gg = s.n_ground * s.n_ground;
    if (w >= 0 && s.weights) {
        product_terms<G>(s.n_ground, pixel_terms(s, table, gg, w, terms), in, out);
    } else if (w >= 0 && four_nodes(s)) {
        if constexpr (G == G5 && CORNER_PAIRS) {
            matvec_corners5(corners(s, table, gg, w), in, out);
        } else {
            matvec_corners<G>(s.n_ground, corners(s, table, gg, w), in, out);
        }
    } else if constexpr (G == G5) {
        if (w >= 0) {
            matvec_between5(table + s.node_index[w] * gg, s.node_weight[w], in, out);
        } else {
            matvec5(outside, in, out);
        }
    } else if (w >= 0) {
        matvec_between<G>(s.n_ground, table + s.node_index[w] * gg, s.node_weight[w], in, out);
    } else {
        matvec<G>(s.n_ground, outside, in, out);
    }
}

// The block of window pixel w's own M in k.exact, -1 when M is interpolated (or w < 0).
int64_t exact_slot(const ClassTables& k, int64_t w) {
    return w >= 0 && k.slot != nullptr ? k.slot[w] : -1;
}

// x = M y at window pixel w (its own or the interpolated M) or off the window (w < 0, M0).
template <int G>
void precondition(const Slab& s, const ClassTables& k, int64_t w, const double* y, double* x) {
    const int64_t slot = exact_slot(k, w);
    if (slot >= 0) {
        matvec<G>(s.n_ground, k.exact + slot * s.n_ground * s.n_ground, y, x);
    } else {
        apply_pixel<G>(s, k.inverse, s.n_base, k.inverse_outside, w, y, x);
    }
}

// p = (gamma_c + S) x at window pixel w (interpolated S) or off the window (w < 0, S0).
template <int G>
void pump(const Slab& s, const ClassTables& k, int64_t w, const double* x, double* p) {
    apply_pixel<G>(s, k.generator, s.n_defect, k.outside, w, x, p);
    for (int64_t i = 0; i < width<G>(s.n_ground); ++i) {
        p[i] += s.rate * x[i];
    }
}

void zero_off_segment(const Slab& s, int64_t x, int64_t components, double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t stride = row_stride(s);
    for (int64_t c = 0; c < components; ++c) {
        std::fill(rows + c * stride, rows + c * stride + span.start, 0.0);
        std::fill(rows + c * stride + span.end, rows + c * stride + s.box_y, 0.0);
    }
}

// Pass 1 of A M y on the mask segment of row x: rows = (gamma_c + S) M y, stored = M y; y_stride
// and stored_stride are the entries between their components.
template <int G, class Y>
void pump_row(const Slab& s, const ClassTables& k, const Y* y, int64_t y_stride, double* stored,
              int64_t stored_stride, int64_t x, double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t stride = row_stride(s), g = width<G>(s.n_ground);
    double yv[MAX_GROUND], xv[MAX_GROUND], pv[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        const int64_t w = j >= run.start && j < run.end ? window_index(s, x, j) : -1;
        gather<G>(s, y, y_stride, packed, yv);
        precondition<G>(s, k, w, yv, xv);
        pump<G>(s, k, w, xv, pv);
        for (int64_t c = 0; c < g; ++c) {
            rows[c * stride + j] = pv[c];
        }
        for (int64_t c = 0; c < g; ++c) {
            stored[c * stored_stride + packed] = xv[c];
        }
    }
}

// Pass 3 of A M y on the mask segment of row x: out = M y - rows (the convolution), with M y the
// x that pass 1 stored in out (components `stride` doubles apart).
void update_row(const Slab& s, double* out, int64_t stride, int64_t x, const double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t row = row_stride(s), width = span.end - span.start;
    for (int64_t c = 0; c < s.n_ground; ++c) {
        double* o = out + c * stride + span.packed;
        const double* r = rows + c * row + span.start;
        for (int64_t i = 0; i < width; ++i) {
            o[i] -= r[i];
        }
    }
}

// rows = 0 on the mask segment of row x, and stored ([g][P], ResidualRows' delta) = M 0 = 0
// there.
void zero_segment(const Slab& s, int64_t x, double* rows, double* stored) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t stride = row_stride(s), width = span.end - span.start;
    for (int64_t c = 0; c < s.n_ground; ++c) {
        std::fill(rows + c * stride + span.start, rows + c * stride + span.end, 0.0);
        std::fill(stored + c * s.pixels + span.packed, stored + c * s.pixels + span.packed + width,
                  0.0);
    }
}

// rows += m (S - S0) p_th on the window part of row x (the drive interpolated on the class's
// drive_table rows `table`; 0 off the window, where S = S0); returns its |.|^2 over the row.
double add_drive(const Slab& s, const double* table, int64_t x, double* rows) {
    const Run run = window_run(s, x);
    const int64_t stride = row_stride(s), g = s.n_ground;
    double d[MAX_GROUND];
    double squares = 0.0;
    for (int64_t j = run.start; j < run.end; ++j) {
        const int64_t w = window_index(s, x, j);
        if (s.weights) {
            drive(g, pixel_terms(s, table, g, w, s.n_defect), d);
        } else if (four_nodes(s)) {
            drive(g, corners(s, table, g, w), d);
        } else {
            drive(g, table + s.node_index[w] * g, s.node_weight[w], d);
        }
        for (int64_t c = 0; c < g; ++c) {
            rows[c * stride + j] += d[c];
            squares += d[c] * d[c];
        }
    }
    return squares;
}

// Pass 3 of b - A M y on the mask segment of row x: out = rows (the convolution) - M y, with M y
// from stored ([g][P]); returns |out|^2 over the segment. out has its components `stride`
// doubles apart.
template <int G>
double residual_row(const Slab& s, const double* stored, double* out, int64_t stride, int64_t x,
                    const double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t row = row_stride(s), g = width<G>(s.n_ground);
    double xv[MAX_GROUND] = {};
    double residual = 0.0;
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        gather<G>(s, stored, s.pixels, packed, xv);
        for (int64_t c = 0; c < g; ++c) {
            const double convolved = rows[c * row + j];
            const double r = convolved - xv[c];
            out[c * stride + packed] = r;
            residual += r * r;
        }
    }
    return residual;
}

// The dwell time's row work: rows = I on the window and the mask; partial[x] = (sum a I G * I,
// sum a I^2) over the row, a the slab's area weight (1 without one).
class DwellRows : public RowWork {
  public:
    DwellRows(const Slab& s, const double* intensity, double* partial)
        : s_(s), intensity_(intensity), partial_(partial) {}

    void fill(int64_t x, double* rows) const override {
        const Run run = window_run(s_, x);
        std::fill(rows, rows + s_.box_y, 0.0);
        for (int64_t j = run.start; j < run.end; ++j) {
            rows[j] = intensity_[window_index(s_, x, j)];
        }
    }

    void drain(int64_t x, const double* rows) const override {
        const Run run = window_run(s_, x);
        const double* weight = s_.weight.empty() ? nullptr : s_.weight.data() + x * s_.box_y;
        double spread = 0.0, norm = 0.0;
        for (int64_t j = run.start; j < run.end; ++j) {
            const double i = intensity_[window_index(s_, x, j)];
            const double a = weight == nullptr ? 1.0 : weight[j];
            spread += a * i * rows[j];
            norm += a * i * i;
        }
        partial_[DWELL_SUMS * x] = spread;
        partial_[DWELL_SUMS * x + 1] = norm;
    }

    bool plain() const override { return true; }

  private:
    const Slab& s_;
    const double* intensity_;
    double* partial_;
};

// delta ([g][P]) = M y on the mask segment of row x, y's components `stride` doubles apart.
template <int G>
void precondition_row(const Slab& s, const ClassTables& k, const double* y, int64_t stride,
                      double* delta, int64_t x) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t g = width<G>(s.n_ground);
    double yv[MAX_GROUND], xv[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        gather<G>(s, y, stride, packed, yv);
        precondition<G>(s, k, j >= run.start && j < run.end ? window_index(s, x, j) : -1, yv, xv);
        for (int64_t c = 0; c < g; ++c) {
            delta[c * s.pixels + packed] = xv[c];
        }
    }
}

// y = M^-1 delta on the mask segment of row x: delta [g][P], y's components `stride` doubles apart.
template <int G>
void warm_row(const Slab& s, const ClassTables& k, double tau, const double* delta, double* y,
              int64_t stride, int64_t x) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t g = width<G>(s.n_ground);
    double values[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        gather<G>(s, delta, s.pixels, packed, values);
        if (j >= run.start && j < run.end) {
            const int64_t w = window_index(s, x, j);
            if (exact_slot(k, w) >= 0) {
                unprecondition_exact<G>(g, corners(s, k.generator, g * g, w), tau, values);
            } else if (s.weights) {
                unprecondition<G>(g, pixel_terms(s, k.inverse, g * g, w, s.n_base), values);
            } else if (four_nodes(s)) {
                unprecondition<G>(g, corners(s, k.inverse, g * g, w), values);
            } else {
                unprecondition<G>(g, k.inverse + s.node_index[w] * g * g, s.node_weight[w], values);
            }
        } else {
            unprecondition_outside(g, k.outside, tau, values);
        }
        for (int64_t c = 0; c < g; ++c) {
            y[c * stride + packed] = values[c];
        }
    }
}

// Columns (c, q), c < g, of E = Z^T A M Z (block_matrix): pixel q's M e_c and (gamma_c + S) M e_c,
// that pixel's own M on the diagonal and minus G's first diagonal block times the pump in every
// row (row-major [leaf][leaf], hierarchical.h).
template <int G> void block_column(const Slab& s, const ClassTables& k, int64_t q, double* e) {
    const int64_t p = std::ssize(s.block), g = width<G>(s.n_ground), z = g * p;
    const int64_t box = s.block[static_cast<std::size_t>(q)], x = box / s.box_y, j = box % s.box_y;
    const Run run = window_run(s, x);
    const int64_t w = j >= run.start && j < run.end ? window_index(s, x, j) : -1;
    const double* diagonal = s.convolution.factors.data();
    double unit[MAX_GROUND] = {}, xv[MAX_GROUND], pv[MAX_GROUND];
    for (int64_t c = 0; c < g; ++c) {
        unit[c] = 1.0;
        precondition<G>(s, k, w, unit, xv);
        pump<G>(s, k, w, xv, pv);
        unit[c] = 0.0;
        double* column = e + (c * p + q) * z;
        for (int64_t a = 0; a < g; ++a) {
            for (int64_t i = 0; i < p; ++i) {
                const int64_t row = s.block[static_cast<std::size_t>(i)];
                column[a * p + i] = -diagonal[row * s.convolution.leaf + box] * pv[a];
            }
            column[a * p + q] += xv[a];
        }
    }
}

// chi of window row wx.
void chi_row(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
             int64_t wx) {
    const int64_t x = wx + s.offset_x, g = s.n_table, n_v = s.n_velocity;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    std::vector<double> buffer(static_cast<std::size_t>(n_v * g));
    for (int64_t wy = 0; wy < s.window_y; ++wy) {
        const int64_t w = wx * s.window_y + wy, j = wy + s.offset_y;
        const bool on_mask = j >= span.start && j < span.end;
        const auto [values, stride] =
            readout_row(s, on_mask ? deviation + span.packed + j - span.start : nullptr, s.pixels,
                        buffer.data());
        if (s.weights) {
            chi_pixel(g, n_v, stride, tables.thermal,
                      pixel_terms(s, tables.readout, 2 * n_v * g, w, s.n_defect),
                      pixel_terms(s, tables.trace, n_v * g, w, s.n_defect), values, chi + 2 * w);
        } else if (four_nodes(s)) {
            chi_pixel(g, n_v, stride, tables.thermal, corners(s, tables.readout, 2 * n_v * g, w),
                      corners(s, tables.trace, n_v * g, w), values, chi + 2 * w);
        } else {
            const int64_t node = s.node_index[w] * n_v * g;
            chi_pixel(g, n_v, stride, tables.thermal, tables.readout + 2 * node,
                      tables.trace + node, s.node_weight[w], values, chi + 2 * w);
        }
    }
}

// chi of window row wx of a slab of listed nodes for n <= READOUTS_PER_PASS readouts, side by side
// in tables.readout: chi [n][Wx][Wy].
template <int N>
void listed_chi_row(const Slab& s, const ChiTables& tables, int64_t n, const double* deviation,
                    double* chi, int64_t wx) {
    const int64_t x = wx + s.offset_x, g = s.n_ground, row = s.n_velocity * g;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    for (int64_t wy = 0; wy < s.window_y; ++wy) {
        const int64_t w = wx * s.window_y + wy, j = wy + s.offset_y;
        const double* values =
            j >= span.start && j < span.end ? deviation + span.packed + j - span.start : nullptr;
        const Corners<double> readouts = corners(s, tables.readout, 2 * n * row, w);
        const Corners<double> trace = corners(s, tables.trace, row, w);
        double sum[2 * READOUTS_PER_PASS] = {};
        for (int64_t v = 0; v < s.n_velocity; ++v) {
            add_chi_terms<N>(g, v, s.pixels, tables.thermal, readouts, n, trace,
                             class_values(values, g, v, s.pixels), sum);
        }
        for (int64_t r = 0; r < n; ++r) {
            double* out = chi + 2 * (r * s.window_x * s.window_y + w);
            out[0] = sum[2 * r];
            out[1] = sum[2 * r + 1];
        }
    }
}

} // namespace

ClassTables class_tables(const Slab& s, int64_t v) {
    return class_at(
        s, v, {s.generator.data(), s.inverse.data(), s.outside.data(), s.inverse_outside.data()});
}

template <class Y> void OperatorRows<Y>::fill(int64_t x, double* rows) const {
    zero_off_segment(s_, x, s_.n_ground, rows);
    with_ground(s_.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        pump_row<G>(s_, k_, y_, stride_, out_, stride_, x, rows);
    });
}

template <class Y> void OperatorRows<Y>::drain(int64_t x, const double* rows) const {
    update_row(s_, out_, stride_, x, rows);
}

template class OperatorRows<double>;
template class OperatorRows<float>;

void ResidualRows::fill(int64_t x, double* rows) const {
    zero_off_segment(s_, x, s_.n_ground, rows);
    if (y_ != nullptr) {
        with_ground(s_.n_ground, [&]<int G>(std::integral_constant<int, G>) {
            pump_row<G>(s_, k_, y_, stride_, stored_, s_.pixels, x, rows);
        });
    } else {
        zero_segment(s_, x, rows, stored_);
    }
    sums_[RESIDUAL_SUMS * x + 1] = add_drive(s_, table_, x, rows);
}

void ResidualRows::drain(int64_t x, const double* rows) const {
    with_ground(s_.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        sums_[RESIDUAL_SUMS * x] = residual_row<G>(s_, stored_, out_, stride_, x, rows);
    });
}

double dwell_time(const Slab& s, const double* intensity, int32_t threads, double* stage_ms) {
    std::vector<double> partial(static_cast<std::size_t>(DWELL_SUMS * s.box_x), 0.0);
    convolve_box(s, s.buffers, DwellRows(s, intensity, partial.data()), 1, threads, stage_ms);
    double spread = 0.0, norm = 0.0;
    for (int64_t x = 0; x < s.box_x; ++x) { // in row order: the same sum at any thread count
        spread += partial[static_cast<std::size_t>(DWELL_SUMS * x)];
        norm += partial[static_cast<std::size_t>(DWELL_SUMS * x + 1)];
    }
    return norm > 0.0 ? spread / norm : 0.0;
}

std::vector<double> drive_strength(const Slab& s, const double* table, int32_t threads) {
    const int64_t g = s.n_ground, wy = s.window_y;
    const int64_t block = s.n_nodes * s.n_defect * g;
    return drive_strength_map(
        s.window_x, wy, s.n_velocity, g, threads, ROW_CHUNK,
        [&](int64_t v, int64_t w, double* d) { drive(g, corners(s, table + v * block, g, w), d); });
}

void apply_preconditioner(const Slab& s, ClassTables k, const double* y, int64_t stride,
                          double* delta, int32_t threads) {
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        parallel_for(s.box_x, threads, ROW_CHUNK,
                     [&](int64_t x, int32_t) { precondition_row<G>(s, k, y, stride, delta, x); });
    });
}

void warm_start(const Slab& s, ClassTables k, double tau, const double* delta, double* y,
                int64_t stride, int32_t threads) {
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        parallel_for(s.box_x, threads, ROW_CHUNK,
                     [&](int64_t x, int32_t) { warm_row<G>(s, k, tau, delta, y, stride, x); });
    });
}

void block_matrix(const Slab& s, ClassTables k, int32_t threads, double* e) {
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        parallel_for(std::ssize(s.block), threads, 1,
                     [&](int64_t q, int32_t) { block_column<G>(s, k, q, e); });
    });
}

void chi_readout(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
                 int32_t threads) {
    parallel_for(s.window_x, threads, ROW_CHUNK,
                 [&](int64_t wx, int32_t) { chi_row(s, tables, deviation, chi, wx); });
}

void listed_chi_readout(const Slab& s, const ChiTables& tables, int64_t n, const double* deviation,
                        double* chi, int32_t threads) {
    with_readouts(n, [&]<int N>(std::integral_constant<int, N>) {
        parallel_for(s.window_x, threads, ROW_CHUNK, [&](int64_t wx, int32_t) {
            listed_chi_row<N>(s, tables, n, deviation, chi, wx);
        });
    });
}
