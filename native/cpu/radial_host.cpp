// The host side of the GPU radial solves (radial_host.h).
#include "radial_host.h"

#include <algorithm>

#include "pool.h"
#include "radial_control.h"

namespace {

constexpr int64_t DWELL_COLUMNS = 2; // hierarchical.h `send` and `receive` take an even width

} // namespace

bool pixel_maps(const SlabTables& s, std::vector<int32_t>& rows, std::vector<int32_t>& windows) {
    rows = box_indices(s);
    for (const int32_t row : rows) {
        const int64_t wx = row / s.box_y - s.offset_x, wy = row % s.box_y - s.offset_y;
        if (wx < 0 || wx >= s.window_x || wy < 0 || wy >= s.window_y) {
            return false;
        }
        windows.push_back(static_cast<int32_t>(wx * s.window_y + wy));
    }
    return true;
}

ak_status read_radial(const SlabTables& s, const ak_slab_medium& m, RadialHost& r) {
    if (!pixel_maps(s, r.rows, r.windows)) {
        return AK_E_SHAPE;
    }
    const int64_t rows = r.rows.empty() ? 0 : r.rows.back() + 1;
    const ak_status copied = copy_hierarchical(m, rows, r.h);
    r.block = m.block;
    if (copied != AK_OK) {
        return copied;
    } else if (!radial_shape_ok(r.h, r.rows, m.block, s.pixels, s.n_ground)) {
        return AK_E_SHAPE;
    }
    r.size = r.h.leaf << r.h.levels;
    r.ncol = round_up(s.n_velocity * s.n_ground, GEMM_COLUMNS);
    if (m.weight != nullptr) {
        r.weight.assign(m.weight, m.weight + s.box_x * s.box_y);
    }
    return AK_OK;
}

FactorLayout layout_factors(const Hierarchical& h, int64_t size, int64_t ncol) {
    FactorLayout layout;
    layout.entries = size * h.leaf;
    for (int64_t l = 0; l < h.levels; ++l) {
        const int64_t k = round_up(std::max<int64_t>(h.ranks[l], 1), GEMM_ROWS);
        layout.ranks.push_back(k);
        layout.left_at.push_back(layout.entries);
        layout.right_at.push_back(layout.entries + size * k);
        layout.sent_at.push_back(layout.sent);
        layout.entries += 2 * size * k;
        layout.sent += (int64_t{2} << l) * k * ncol;
    }
    return layout;
}

bool radial_shape_ok(const Hierarchical& h, const std::vector<int32_t>& rows, int64_t block,
                     int64_t pixels, int64_t n_ground) {
    return !(h.leaf % GEMM_ROWS != 0 || block < 0 || block > pixels ||
             n_ground * block > RADIAL_BLOCK ||
             (block > 0 && rows[static_cast<std::size_t>(block - 1)] >= h.leaf));
}

void hodlr_product(const Hierarchical& h, const double* in, int64_t width, double* out,
                   int32_t threads) {
    std::vector<double> sent(static_cast<std::size_t>(sent_size(h, width)), 0.0);
    double* sends = sent.data();
    const int64_t blocks = (width + MAX_PRODUCT_WIDTH - 1) / MAX_PRODUCT_WIDTH;
    parallel_for(std::ssize(h.sends) * blocks, threads, 1, [&](int64_t task, int32_t) {
        const int64_t c = task % blocks * MAX_PRODUCT_WIDTH;
        send(h, in + c, width, std::min(MAX_PRODUCT_WIDTH, width - c), sends + c, task / blocks);
    });
    parallel_for(receive_tasks(h) * blocks, threads, 1, [&](int64_t task, int32_t) {
        const int64_t c = task % blocks * MAX_PRODUCT_WIDTH;
        receive(h, in + c, sends + c, width, std::min(MAX_PRODUCT_WIDTH, width - c), out + c,
                task / blocks);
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
