// The host side of the GPU radial solves (radial_host.h).
#include "radial_host.h"

#include <algorithm>

#include "pool.h"

namespace {

constexpr int64_t DWELL_COLUMNS = 2; // hierarchical.h `send` and `receive` take an even width

} // namespace

bool pixel_maps(const SlabTables& s, std::vector<int32_t>& rows, std::vector<int32_t>& windows) {
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end; ++j) {
            const int64_t wx = x - s.offset_x, wy = j - s.offset_y;
            if (wx < 0 || wx >= s.window_x || wy < 0 || wy >= s.window_y) {
                return false;
            }
            rows.push_back(static_cast<int32_t>(x * s.box_y + j));
            windows.push_back(static_cast<int32_t>(wx * s.window_y + wy));
        }
    }
    return true;
}

void hodlr_product(const Hierarchical& h, const double* in, int64_t width, double* out,
                   int32_t threads) {
    std::vector<double> sent(static_cast<std::size_t>(sent_size(h, width)), 0.0);
    double* sends = sent.data();
    const int64_t blocks = (width + MAX_PRODUCT_WIDTH - 1) / MAX_PRODUCT_WIDTH;
    const auto columns = [width](int64_t c) { return std::min(MAX_PRODUCT_WIDTH, width - c); };
    parallel_for(std::ssize(h.sends) * blocks, threads, 1, [&](int64_t task, int32_t) {
        const int64_t c = task % blocks * MAX_PRODUCT_WIDTH;
        send(h, in + c, width, columns(c), sends + c, task / blocks);
    });
    parallel_for(receive_tasks(h) * blocks, threads, 1, [&](int64_t task, int32_t) {
        const int64_t c = task % blocks * MAX_PRODUCT_WIDTH;
        receive(h, in + c, sends + c, width, columns(c), out + c, task / blocks);
    });
}

double hodlr_dwell_time(const Hierarchical& h, const std::vector<int32_t>& rows,
                        const std::vector<int32_t>& windows, const std::vector<double>& weight,
                        const double* intensity, int32_t threads) {
    const int64_t size = h.leaf << h.levels;
    std::vector<double> in(static_cast<std::size_t>(size * DWELL_COLUMNS), 0.0);
    std::vector<double> out(in.size(), 0.0);
    for (std::size_t p = 0; p < rows.size(); ++p) {
        in[static_cast<std::size_t>(rows[p] * DWELL_COLUMNS)] = intensity[windows[p]];
    }
    hodlr_product(h, in.data(), DWELL_COLUMNS, out.data(), threads);
    double spread = 0.0, norm = 0.0;
    for (const int32_t row : rows) {
        const auto b = static_cast<std::size_t>(row);
        const double i = in[b * DWELL_COLUMNS], a = weight.empty() ? 1.0 : weight[b];
        spread += a * i * out[b * DWELL_COLUMNS];
        norm += a * i * i;
    }
    return norm > 0.0 ? spread / norm : 0.0;
}
