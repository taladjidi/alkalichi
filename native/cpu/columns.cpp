#include "columns.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <numbers>

#include "columns_kernels.h"
#include "isa.h"
#include "lit_plan.h"

const RadixKernels& ak_base::column_kernels(int radix) { return kernels_of<Vector2>(radix); }

ColumnKernels select_column_kernels() {
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        return ak_avx2::column_kernels;
    }
#endif
    return ak_base::column_kernels;
}

namespace {

// Appends exp(-2 pi i k / n).
void push_root(int64_t k, int64_t n, std::vector<double>& roots) {
    const double angle = -TWO_PI * static_cast<double>(k) / static_cast<double>(n);
    roots.push_back(std::cos(angle));
    roots.push_back(std::sin(angle));
}

ColumnStage twiddled_stage(int radix, int64_t apart) {
    ColumnStage stage{radix, apart, {}};
    for (int64_t k = 0; k < apart; ++k) {
        for (int64_t p = 1; p < radix; ++p) {
            push_root(p * k, apart * radix, stage.roots);
        }
    }
    return stage;
}

// The radices of n points, at least two: the largest of RADICES first, then the factor they leave,
// if any (n = 700: 10, 10, 7), or 1 (n = 7: 1, 7).
std::vector<int> column_radices(int64_t n) {
    std::vector<int> radices;
    for (const int r : RADICES) {
        for (; n % r == 0; n /= r) {
            radices.push_back(r);
        }
    }
    if (n > 1) {
        radices.push_back(static_cast<int>(n));
    }
    if (radices.size() < 2) {
        radices.insert(radices.begin(), 2 - radices.size(), 1);
    }
    return radices;
}

// RadixKernels middle by the plans of the rest.
void rest_stage(const ColumnPlan& plan, int64_t count, double* band, const double* weight) {
    const int64_t points = plan.stages.back().radix;
    for (int64_t c = 0; c < count; ++c, band += points * POINT) {
        double *re = band, *im = band + BAND_WIDTH;
        fftw_execute_split_dft(plan.rest_forward.get(), re, im, re, im);
        for (int64_t at = 0; at < points; ++at, weight += BAND_WIDTH) {
            for (int j = 0; j < BAND_WIDTH; ++j) {
                re[at * POINT + j] *= weight[j];
                im[at * POINT + j] *= weight[j];
            }
        }
        fftw_execute_split_dft(plan.rest_back.get(), im, re, im, re);
    }
}

// The stages from `depth` on of the `count` consecutive blocks at `band`, the multiplier and the
// stages back: one block after the other, so that a block stays in the L1 cache.
void inner_stages(const ColumnPlan& plan, ColumnKernels kernels, std::size_t depth, int64_t count,
                  double* band, const double* weight) {
    const ColumnStage& stage = plan.stages[depth];
    if (depth + 1 == plan.stages.size()) {
        if (plan.rest_forward != nullptr) {
            rest_stage(plan, count, band, weight);
        } else {
            kernels(stage.radix).middle(count, band, weight);
        }
    } else {
        const int64_t points = stage.radix * stage.apart;
        for (int64_t c = 0; c < count; ++c) {
            double* block = band + c * points * POINT;
            kernels(stage.radix).forward(stage, block);
            inner_stages(plan, kernels, depth + 1, stage.radix, block,
                         weight + c * points * BAND_WIDTH);
            kernels(stage.radix).back(stage, block);
        }
    }
}

} // namespace

ColumnPlan plan_columns(int64_t n, int64_t lit) {
    const std::vector<int> radices = column_radices(n);
    ColumnPlan plan;
    plan.n = n;
    plan.lit = lit;
    int64_t apart = n;
    for (std::size_t s = 0; s + 1 < radices.size(); ++s) {
        apart /= radices[s];
        plan.stages.push_back(twiddled_stage(radices[s], apart));
    }
    const int last = radices.back();
    plan.stages.push_back({last, 1, {}});
    if (last > 1 && std::ranges::find(RADICES, last) == std::end(RADICES)) {
        const ComplexBuffer band = complex_buffer(static_cast<std::size_t>(last * BAND_WIDTH));
        if (band == nullptr) {
            throw std::bad_alloc();
        }
        double *re = &band[0][0], *im = re + BAND_WIDTH;
        plan.rest_forward = band_plan(last, BAND_WIDTH, re, im);
        plan.rest_back = band_plan(last, BAND_WIDTH, im, re); // back: the parts swapped
        plan.ok = plan.rest_forward != nullptr && plan.rest_back != nullptr;
    }
    plan.all_inputs = lit > (radices[0] + 1) / 2 * plan.stages[0].apart;
    return plan;
}

std::size_t column_scratch(const ColumnPlan& plan) {
    return static_cast<std::size_t>(plan.n * BAND_WIDTH);
}

std::vector<double> band_weight(const ColumnPlan& plan, const std::vector<double>& multiplier,
                                int64_t half) {
    std::vector<int> radices;
    for (const ColumnStage& stage : plan.stages) {
        radices.push_back(stage.radix);
    }
    const std::vector<int64_t> frequency = frequencies(static_cast<int>(plan.n), radices);
    std::vector<double> weight(static_cast<std::size_t>(plan.n * padded_columns(half)), 0.0);
    for (int64_t j = 0; j < half; ++j) {
        double* band = weight.data() + j / BAND_WIDTH * BAND_WIDTH * plan.n + j % BAND_WIDTH;
        for (int64_t at = 0; at < plan.n; ++at) {
            const int64_t from = frequency[static_cast<std::size_t>(at)] * half + j;
            band[at * BAND_WIDTH] = multiplier[static_cast<std::size_t>(from)];
        }
    }
    return weight;
}

void convolve_band(const ColumnPlan& plan, ColumnKernels kernels, const double* weight,
                   fftw_complex* field, int64_t stride, fftw_complex* scratch) {
    const int first = plan.stages[0].radix, inputs = plan.all_inputs ? 1 : 0;
    double *rows = &field[0][0], *band = &scratch[0][0];
    const RadixKernels& radix = kernels(first);
    radix.enter[inputs](plan, rows, stride, band);
    inner_stages(plan, kernels, 1, first, band, weight);
    radix.leave[inputs](plan, band, rows, stride);
}
