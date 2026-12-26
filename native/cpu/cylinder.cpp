// Photon fluxes between the annuli of an infinite cylinder: ak_cylinder_flux, the line quadrature
// of alkalichi/trapping.py cylinder_operator.
//
// A line of impact parameter y in annulus m crosses the outer bounds of the annuli k >= m at
// +-h_k, h_k = sqrt(bound_k^2 - y^2), and at the b-weighted positions +-d_k. Its mirror symmetry
// folds the two segments of an annulus: with S the flight integral, P[i][j] = S(d_i + d_j),
// M[i][j] = S(|d_i - d_j|), d = 0 below m and D the second difference in i and j, the photons born
// in annulus a and absorbed in b, times b_a, are
//   D M[a][b] - D P[a][b],  plus b_a times the length in a if a = b,
// those that escape the first difference in a of P[n-1][a] - M[n-1][a]. The pairs are symmetric,
// so half of them is computed.
//
// S and d round to about eps S and eps d, and a flux is divided by b_a: where b_a << 1 the
// differences must be of one line's S at neighbouring d, whose rounding is largely the same. They
// are therefore taken line by line, and only the fluxes are summed. Each is taken across the more
// transparent annulus first, or its row, divided by the smaller b, would not telescope to 1.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <utility>
#include <vector>

#include "alkalichi/backend.h"
#include "checks.h"
#include "export.h"
#include "pool.h"

namespace {

// Blocks of annuli, one pool task and one buffer of fluxes each: more than the performance cores of
// the machines (12 on the M3 Max) to balance them, a fixed number so that the sums do not depend on
// the thread count.
constexpr int64_t BLOCKS = 32;

// ln S as a cubic spline of ln s.
struct FlightTable {
    int64_t intervals;
    const double* knots;        // [intervals + 1], uniform
    const double* coefficients; // [AK_SPLINE_TERMS][intervals], highest power first
    double per_step;            // 1 / knot spacing
};

// The lines through the annuli, L per annulus, line l in annulus l / L.
struct Lines {
    int64_t per_annulus;
    std::vector<double> weight; // [n L], m: dy
    std::vector<double> depth;  // [n L][n + 1], m: d at bound k, 0 up to the line's annulus
};

// S from the crossing d_i of a line to its crossings -d_j (sum) and d_j (gap), j <= i.
struct Flights {
    std::vector<double> sum;
    std::vector<double> gap;
};

FlightTable flight_table(int64_t n_knots, const double* knots, const double* coefficients) {
    const int64_t intervals = n_knots - 1;
    return FlightTable{intervals, knots, coefficients,
                       static_cast<double>(intervals) / (knots[intervals] - knots[0])};
}

// ln S at x = ln s; -inf at x = -inf (s = 0). A knot index off by one from rounding continues the
// neighbouring cubic, equal there to third order.
double log_flight(const FlightTable& table, double x) {
    const double low = table.knots[0];
    const double inside = std::clamp(x, low, table.knots[table.intervals]);
    const int64_t i =
        std::min(static_cast<int64_t>((inside - low) * table.per_step), table.intervals - 1);
    const double u = inside - table.knots[i];
    const double* c = table.coefficients + i;
    const int64_t m = table.intervals;
    const double cubic = ((c[0] * u + c[m]) * u + c[2 * m]) * u + c[3 * m];
    return cubic + std::min(x - low, 0.0);
}

// S(s) in place of each of the count s: proportional to s below the table, constant above, 0 at
// s <= 0. Three loops, since the two calls to libm keep the cubic from being scheduled across
// pairs.
void flights(const FlightTable& table, int64_t count, double* s) {
    for (int64_t k = 0; k < count; ++k) {
        s[k] = std::log(s[k] > 0.0 ? s[k] : 0.0);
    }
    for (int64_t k = 0; k < count; ++k) {
        s[k] = log_flight(table, s[k]);
    }
    for (int64_t k = 0; k < count; ++k) {
        s[k] = std::exp(s[k]);
    }
}

// b-weighted half chords (depth, by bound) of the line y in annulus m, by the summation by parts of
// trapping._scaled_half_chords (h itself, bit for bit, for b = 1), and dy times its length in each
// annulus, added to length.
void trace_line(int64_t n, const double* bounds, const double* scale, int64_t m, double y,
                double dy, double* depth, double* length) {
    double steps = 0.0;
    double inner = 0.0;
    for (int64_t k = m; k < n; ++k) {
        const double half = std::sqrt(bounds[k + 1] * bounds[k + 1] - y * y);
        steps += k > m ? (scale[k] - scale[k - 1]) * inner : 0.0;
        depth[k + 1] = scale[k] * half - steps;
        length[k] += dy * (2.0 * (half - inner));
        inner = half;
    }
}

// Every line, y = bound_out - width u^2 at the nodes u; length zeroed, then summed over them.
Lines trace_lines(int64_t n, const double* bounds, const double* scale, int32_t n_lines,
                  const double* node, const double* weight, double* length) {
    Lines lines{n_lines, std::vector<double>(n * n_lines),
                std::vector<double>(n * n_lines * (n + 1))};
    std::fill(length, length + n, 0.0);
    for (int64_t l = 0; l < n * n_lines; ++l) {
        const int64_t m = l / n_lines;
        const double u = node[l % n_lines];
        const double width = bounds[m + 1] - bounds[m];
        lines.weight[l] = 4.0 * width * u * weight[l % n_lines]; // |dy/du| du, and the line at -y
        trace_line(n, bounds, scale, m, bounds[m + 1] - width * u * u, lines.weight[l],
                   lines.depth.data() + l * (n + 1), length);
    }
    return lines;
}

void flights_from(const FlightTable& table, const double* depth, int64_t m, int64_t i,
                  Flights& row) {
    for (int64_t j = m; j <= i; ++j) {
        row.sum[j] = depth[i] + depth[j];
        row.gap[j] = depth[i] - depth[j];
    }
    flights(table, i - m + 1, row.sum.data() + m);
    flights(table, i - m + 1, row.gap.data() + m);
}

// Second difference of f over the bounds of two annuli, from its rows at the outer and the inner
// bound of the first, both at the inner bound of the second; across the first annulus first, or
// across the second.
double second_difference(const double* outer, const double* inner, bool first) {
    if (first) {
        return (outer[1] - inner[1]) - (outer[0] - inner[0]);
    } else {
        return (outer[1] - outer[0]) - (inner[1] - inner[0]);
    }
}

// Start of row a of a packed lower triangle.
int64_t packed(int64_t a) { return a * (a + 1) / 2; }

// Adds the line of weight dy in annulus m to flux, times the emitter's scale: rows a < n hold the
// pairs b < a, then what a loses of its own length; row n the escape.
void add_line(const FlightTable& table, const double* scale, int64_t n, int64_t m, double dy,
              const double* depth, Flights& outer, Flights& inner, double* flux) {
    flights_from(table, depth, m, m, inner);
    for (int64_t a = m; a < n; ++a) {
        flights_from(table, depth, m, a + 1, outer);
        double* row = flux + packed(a);
        for (int64_t b = m; b < a; ++b) {
            const bool first = scale[a] < scale[b];
            row[b] += dy * (second_difference(&outer.gap[b], &inner.gap[b], first) -
                            second_difference(&outer.sum[b], &inner.sum[b], first));
        }
        row[a] += dy * ((outer.sum[a + 1] - outer.sum[a]) - (outer.sum[a] - inner.sum[a]) +
                        2.0 * outer.gap[a]);
        std::swap(outer, inner);
    }
    double* wall = flux + packed(n);
    for (int64_t a = m; a < n; ++a) {
        wall[a] += dy * ((inner.sum[a + 1] - inner.sum[a]) - (inner.gap[a + 1] - inner.gap[a]));
    }
}

// Block of annulus m: up and down the blocks in turn, since the lines of m cost (n - m)^2.
int64_t block_of(int64_t m) {
    const int64_t place = m % (2 * BLOCKS);
    return std::min(place, 2 * BLOCKS - 1 - place);
}

// Fluxes of the lines of one block of annuli, as add_line lays them out.
std::vector<double> block_flux(const FlightTable& table, const Lines& lines, const double* scale,
                               int64_t n, int64_t block) {
    std::vector<double> flux(packed(n + 1));
    Flights outer{std::vector<double>(n + 1), std::vector<double>(n + 1)};
    Flights inner = outer;
    for (int64_t l = 0; l < n * lines.per_annulus; ++l) {
        const int64_t m = l / lines.per_annulus;
        if (block_of(m) == block) {
            add_line(table, scale, n, m, lines.weight[l], lines.depth.data() + l * (n + 1), outer,
                     inner, flux.data());
        }
    }
    return flux;
}

// The full matrix, wall last, from the packed fluxes summed over the blocks.
void unpack(int64_t n, const double* packed_flux, const double* scale, const double* length,
            double* flux) {
    const int64_t stride = n + 1;
    const double* wall = packed_flux + packed(n);
    for (int64_t a = 0; a < n; ++a) {
        const double* row = packed_flux + packed(a);
        for (int64_t b = 0; b < a; ++b) {
            flux[a * stride + b] = row[b] / scale[a];
            flux[b * stride + a] = row[b] / scale[b];
        }
        flux[a * stride + a] = length[a] - row[a] / scale[a];
        flux[a * stride + n] = wall[a] / scale[a];
    }
}

ak_status check_cylinder(int64_t n, int32_t n_lines, int64_t n_knots,
                         std::initializer_list<const double*> arrays) {
    if (n < 1 || n_lines < 1 || n_knots < 2) {
        return AK_E_SHAPE;
    }
    for (const double* array : arrays) {
        if (array == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(array)) {
            return AK_E_ALIGN;
        }
    }
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_cylinder_flux(int64_t n, const double* bounds,
                                                const double* scale, int32_t n_lines,
                                                const double* node, const double* weight,
                                                int64_t n_knots, const double* knots,
                                                const double* coefficients, double* flux,
                                                double* length, int32_t n_threads) {
    const ak_status checked = check_cylinder(
        n, n_lines, n_knots, {bounds, scale, node, weight, knots, coefficients, flux, length});
    if (checked != AK_OK) {
        return checked;
    }
    try {
        const FlightTable table = flight_table(n_knots, knots, coefficients);
        const Lines lines = trace_lines(n, bounds, scale, n_lines, node, weight, length);
        std::vector<std::vector<double>> blocks(std::min(n, BLOCKS));
        parallel_for(static_cast<int64_t>(blocks.size()),
                     std::min(n_threads, Pool::physical_cores()), 1, [&](int64_t block, int32_t) {
                         blocks[block] = block_flux(table, lines, scale, n, block);
                     });
        // in block order, whichever thread ran them
        for (std::size_t block = 1; block < blocks.size(); ++block) {
            std::transform(blocks[0].begin(), blocks[0].end(), blocks[block].begin(),
                           blocks[0].begin(), std::plus<>());
        }
        unpack(n, blocks[0].data(), scale, length, flux);
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
