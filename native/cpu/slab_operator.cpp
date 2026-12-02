// Pixel work of the tier-2 plane slab (slab_operator.h): g x g products per packed pixel, the
// interpolated tables of the window, and the chi readout. The kernels are templated on the number
// of ground states so the compiler unrolls and vectorises the column-major products at g = 8 and
// g = 5 (G = 0: any g, a run-time loop).
#include "slab_operator.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#include "pool.h"
#include "small.h"

namespace {

constexpr int64_t DWELL_SUMS = 2; // per box row: spread <I, G * I>, then norm <I, I>
constexpr int64_t ROW_CHUNK = 1;  // window rows per pool task in warm_start and chi_readout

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

// Calls body(std::integral_constant<int, G>) with G = g for the unrolled sizes, else G = 0.
template <class Body> void with_ground(int64_t g, Body&& body) {
    if (g == 8) {
        body(std::integral_constant<int, 8>{});
    } else if (g == 5) {
        body(std::integral_constant<int, 5>{});
    } else {
        body(std::integral_constant<int, 0>{});
    }
}

template <int G> int64_t width(int64_t g) { return G > 0 ? G : g; }

// out = A y, A a column-major g x g block.
template <int G> void matvec(int64_t g_, const double* a, const double* y, double* out) {
    const int64_t g = width<G>(g_);
    for (int64_t i = 0; i < g; ++i) {
        out[i] = a[i] * y[0];
    }
    for (int64_t j = 1; j < g; ++j) {
        for (int64_t i = 0; i < g; ++i) {
            out[i] += a[j * g + i] * y[j];
        }
    }
}

// out = ((1 - t) A0 + t A1) y, A0 and A1 consecutive column-major blocks.
template <int G>
void matvec_between(int64_t g_, const double* a0, double t, const double* y, double* out) {
    const int64_t g = width<G>(g_);
    const double* a1 = a0 + g * g;
    for (int64_t i = 0; i < g; ++i) {
        out[i] = 0.0;
    }
    for (int64_t j = 0; j < g; ++j) {
        const double y0 = (1.0 - t) * y[j], y1 = t * y[j];
        for (int64_t i = 0; i < g; ++i) {
            out[i] += a0[j * g + i] * y0 + a1[j * g + i] * y1;
        }
    }
}

template <int G> void gather(const Slab& s, const double* y, int64_t p, double* values) {
    for (int64_t c = 0; c < width<G>(s.n_ground); ++c) {
        values[c] = y[c * s.pixels + p];
    }
}

// x = M y at window pixel w (interpolated M) or off the window (w < 0, M0).
template <int G>
void precondition(const Slab& s, const ClassTables& k, int64_t w, const double* y, double* x) {
    if (w >= 0) {
        const int64_t gg = s.n_ground * s.n_ground;
        matvec_between<G>(s.n_ground, k.inverse + s.node_index[w] * gg, s.node_weight[w], y, x);
    } else {
        matvec<G>(s.n_ground, k.inverse_outside, y, x);
    }
}

// p = (gamma_c + S) x at window pixel w (interpolated S) or off the window (w < 0, S0).
template <int G>
void pump(const Slab& s, const ClassTables& k, int64_t w, const double* x, double* p) {
    if (w >= 0) {
        const int64_t gg = s.n_ground * s.n_ground;
        matvec_between<G>(s.n_ground, k.generator + s.node_index[w] * gg, s.node_weight[w], x, p);
    } else {
        matvec<G>(s.n_ground, k.outside, x, p);
    }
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

// Pass 1 of A M y on the mask segment of row x: rows = (gamma_c + S) M y, stored = M y.
template <int G>
void pump_row(const Slab& s, const ClassTables& k, const double* y, double* stored, int64_t x,
              double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t stride = row_stride(s), g = width<G>(s.n_ground);
    double yv[MAX_GROUND], xv[MAX_GROUND], pv[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        const int64_t w = j >= run.start && j < run.end ? window_index(s, x, j) : -1;
        gather<G>(s, y, packed, yv);
        precondition<G>(s, k, w, yv, xv);
        pump<G>(s, k, w, xv, pv);
        for (int64_t c = 0; c < g; ++c) {
            rows[c * stride + j] = pv[c];
        }
        if (stored != nullptr) {
            for (int64_t c = 0; c < g; ++c) {
                stored[c * s.pixels + packed] = xv[c];
            }
        } else {
            // pass 3 recomputes M y
        }
    }
}

// Pass 3 of A M y on the mask segment of row x: out = M y - rows (the convolution).
template <int G>
void update_row(const Slab& s, const ClassTables& k, const double* y, const double* stored,
                double* out, int64_t x, const double* rows) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t stride = row_stride(s), g = width<G>(s.n_ground);
    double yv[MAX_GROUND], xv[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        if (stored != nullptr) {
            gather<G>(s, stored, packed, xv);
        } else {
            gather<G>(s, y, packed, yv);
            precondition<G>(s, k, j >= run.start && j < run.end ? window_index(s, x, j) : -1, yv,
                            xv);
        }
        for (int64_t c = 0; c < g; ++c) {
            out[c * s.pixels + packed] = xv[c] - rows[c * stride + j];
        }
    }
}

// d = ((1 - t) S_i + t S_(i+1) - S0) p_th at window pixel w: exactly 0 where S = S0.
void drive(const Slab& s, const ClassTables& k, int64_t w, const double* thermal, double* d) {
    const int64_t g = s.n_ground, gg = g * g;
    const double t = s.node_weight[w];
    const double* a0 = k.generator + s.node_index[w] * gg;
    const double* a1 = a0 + gg;
    std::fill(d, d + g, 0.0);
    for (int64_t h = 0; h < g; ++h) {
        for (int64_t c = 0; c < g; ++c) {
            const int64_t e = h * g + c;
            d[c] += ((1.0 - t) * a0[e] + t * a1[e] - k.outside[e]) * thermal[h];
        }
    }
}

// The dwell time's row work: rows = I on the window and the mask; partial[x] = (sum I G * I,
// sum I^2) over the row.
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
        double spread = 0.0, norm = 0.0;
        for (int64_t j = run.start; j < run.end; ++j) {
            const double i = intensity_[window_index(s_, x, j)];
            spread += i * rows[j];
            norm += i * i;
        }
        partial_[DWELL_SUMS * x] = spread;
        partial_[DWELL_SUMS * x + 1] = norm;
    }

  private:
    const Slab& s_;
    const double* intensity_;
    double* partial_;
};

// y = M^-1 delta at window pixel w: LU of the interpolated M.
void unprecondition(const Slab& s, const ClassTables& k, int64_t w, double* values) {
    const int64_t g = s.n_ground, gg = g * g;
    const double t = s.node_weight[w];
    const double* a0 = k.inverse + s.node_index[w] * gg;
    double a[MAX_GROUND * MAX_GROUND];
    int pivots[MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        a[e] = (1.0 - t) * a0[e] + t * a0[gg + e];
    }
    if (small_getrf(static_cast<int>(g), a, pivots) != 0) {
        std::fill(values, values + g, 0.0); // singular M: start this pixel from y = 0
    } else {
        small_getrs(static_cast<int>(g), 1, a, pivots, values);
    }
}

void warm_row(const Slab& s, const ClassTables& k, double tau, const double* delta, double* y,
              int64_t x) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const Run run = window_run(s, x);
    const int64_t g = s.n_ground;
    double values[MAX_GROUND], pumped[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        gather<0>(s, delta, packed, values);
        if (j >= run.start && j < run.end) {
            unprecondition(s, k, window_index(s, x, j), values);
        } else {
            matvec<0>(g, k.outside, values, pumped);
            for (int64_t c = 0; c < g; ++c) {
                values[c] -= tau * pumped[c];
            }
        }
        for (int64_t c = 0; c < g; ++c) {
            y[c * s.pixels + packed] = values[c];
        }
    }
}

// chi of window row wx.
void chi_row(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
             int64_t wx) {
    const int64_t x = wx + s.offset_x, g = s.n_ground, n_v = s.n_velocity;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    for (int64_t wy = 0; wy < s.window_y; ++wy) {
        const int64_t w = wx * s.window_y + wy, j = wy + s.offset_y;
        const bool on_mask = j >= span.start && j < span.end;
        const int64_t packed = span.packed + j - span.start;
        const double t = s.node_weight[w];
        const int64_t node = s.node_index[w] * n_v * g, next = node + n_v * g;
        double re = 0.0, im = 0.0;
        for (int64_t v = 0; v < n_v; ++v) {
            double num_re = 0.0, num_im = 0.0, den = 0.0;
            for (int64_t c = 0; c < g; ++c) {
                const int64_t e = v * g + c;
                const double f = tables.thermal[c] +
                                 (on_mask ? deviation[(v * g + c) * s.pixels + packed] : 0.0);
                num_re += ((1.0 - t) * tables.readout[2 * (node + e)] +
                           t * tables.readout[2 * (next + e)]) *
                          f;
                num_im += ((1.0 - t) * tables.readout[2 * (node + e) + 1] +
                           t * tables.readout[2 * (next + e) + 1]) *
                          f;
                den += ((1.0 - t) * tables.trace[node + e] + t * tables.trace[next + e]) * f;
            }
            re += num_re / den;
            im += num_im / den;
        }
        chi[2 * w] = re;
        chi[2 * w + 1] = im;
    }
}

} // namespace

ClassTables class_tables(const Slab& s, int64_t v) {
    const int64_t gg = s.n_ground * s.n_ground;
    return {s.generator.data() + v * s.n_nodes * gg, s.inverse.data() + v * s.n_nodes * gg,
            s.outside.data() + v * gg, s.inverse_outside.data() + v * gg};
}

void OperatorRows::fill(int64_t x, double* rows) const {
    zero_off_segment(s_, x, s_.n_ground, rows);
    with_ground(s_.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        pump_row<G>(s_, k_, y_, stored_, x, rows);
    });
}

void OperatorRows::drain(int64_t x, const double* rows) const {
    with_ground(s_.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        update_row<G>(s_, k_, y_, stored_, out_, x, rows);
    });
}

void DriveRows::fill(int64_t x, double* rows) const {
    const Run run = window_run(s_, x);
    const int64_t stride = row_stride(s_);
    double d[MAX_GROUND];
    for (int64_t c = 0; c < s_.n_ground; ++c) {
        std::fill(rows + c * stride, rows + c * stride + s_.box_y, 0.0);
    }
    for (int64_t j = run.start; j < run.end; ++j) {
        drive(s_, k_, window_index(s_, x, j), thermal_, d);
        for (int64_t c = 0; c < s_.n_ground; ++c) {
            rows[c * stride + j] = d[c];
        }
    }
}

void DriveRows::drain(int64_t x, const double* rows) const {
    const RowSpan& span = s_.rows[static_cast<std::size_t>(x)];
    const int64_t stride = row_stride(s_);
    for (int64_t c = 0; c < s_.n_ground; ++c) {
        std::memcpy(b_ + c * s_.pixels + span.packed, rows + c * stride + span.start,
                    sizeof(double) * (span.end - span.start));
    }
}

double dwell_time(const Slab& s, const double* intensity, int32_t threads, double* stage_ms) {
    std::vector<double> partial(static_cast<std::size_t>(DWELL_SUMS * s.box_x), 0.0);
    convolve_box(s, DwellRows(s, intensity, partial.data()), 1, threads, stage_ms);
    double spread = 0.0, norm = 0.0;
    for (int64_t x = 0; x < s.box_x; ++x) { // in row order: the same sum at any thread count
        spread += partial[static_cast<std::size_t>(DWELL_SUMS * x)];
        norm += partial[static_cast<std::size_t>(DWELL_SUMS * x + 1)];
    }
    return norm > 0.0 ? spread / norm : 0.0;
}

void warm_start(const Slab& s, ClassTables k, double tau, const double* delta, double* y,
                int32_t threads) {
    parallel_for(s.box_x, threads, ROW_CHUNK,
                 [&](int64_t x, int32_t) { warm_row(s, k, tau, delta, y, x); });
}

void chi_readout(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
                 int32_t threads) {
    parallel_for(s.window_x, threads, ROW_CHUNK,
                 [&](int64_t wx, int32_t) { chi_row(s, tables, deviation, chi, wx); });
}
