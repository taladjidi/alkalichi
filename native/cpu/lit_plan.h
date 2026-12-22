#ifndef ALKALICHI_CPU_LIT_PLAN_H
#define ALKALICHI_CPU_LIT_PLAN_H

#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

#include "slab_tables.h"

// Host plan of the fused, pruned convolution of a plane slab's box, shared by the CUDA and Metal
// libraries (lit_fft.cu, lit_fft.metal): the radices of each axis, the multiplier in the order the
// transforms leave the frequencies, and the box rows from the first to the last that hold a mask
// pixel. The CPU library's columns (columns.cpp) take the radices, the order and the rows.

constexpr int RADICES[] = {16, 15, 12, 10, 9, 8, 6, 5, 4, 3, 2}; // of a stage, descending
constexpr int LIT_STAGES = 5;                                    // stages of a line at most

// The transforms along one axis of the box: n = the product of its radices, first stage first.
struct LitAxis {
    int n = 0, stages = 0;
    int radix[LIT_STAGES] = {};
    int shift = 0; // a block transforms 1 << shift neighbouring lines
};

// The mask segment [x, y) of a box row, both 0 off the mask.
struct LitSpan {
    int32_t x, y;
};

// The box rows from the first to the last with a mask.
struct LitRows {
    int first = 0;
    std::vector<LitSpan> spans;
};

// radix[0 .. stages) = `stages` of RADICES[from ..], descending, whose product is n; false if none.
inline bool split(int n, int stages, std::size_t from, int* radix) {
    if (stages == 0) {
        return n == 1;
    }
    for (std::size_t r = from; r < std::size(RADICES); ++r) {
        if (n % RADICES[r] == 0 && split(n / RADICES[r], stages - 1, r, radix + 1)) {
            radix[0] = RADICES[r];
            return true;
        }
    }
    return false;
}

// The fewest stages for a line of n points of `size` bytes, then the smallest largest radix, with
// at most 1 << max_shift lines in the `memory` bytes a block shares; none without a plan or when a
// line does not fit.
inline std::optional<LitAxis> plan_axis(int64_t n, int max_shift, int64_t size, int64_t memory) {
    if (n * size > memory) {
        return std::nullopt;
    }
    LitAxis axis;
    axis.n = static_cast<int>(n);
    while (axis.shift < max_shift && (n * size << (axis.shift + 1)) <= memory) {
        ++axis.shift;
    }
    for (axis.stages = 2; axis.stages <= LIT_STAGES; ++axis.stages) { // ENTER and LEAVE need two
        for (std::size_t from = std::size(RADICES); from-- > 0;) {
            if (split(axis.n, axis.stages, from, axis.radix)) {
                return axis;
            }
        }
    }
    return std::nullopt;
}

inline std::span<const int> stages_of(const LitAxis& axis) {
    return {axis.radix, static_cast<std::size_t>(axis.stages)};
}

// The frequency at each of the n points of a line transformed by the stages `radix`: the digits of
// the point in reverse order.
inline std::vector<int64_t> frequencies(int n, std::span<const int> radix) {
    std::vector<int64_t> f(static_cast<std::size_t>(n));
    for (int at = 0; at < n; ++at) {
        int m = n, rest = at, weight = 1, frequency = 0;
        for (const int r : radix) {
            m /= r;
            frequency += weight * (rest / m);
            rest %= m;
            weight *= r;
        }
        f[static_cast<std::size_t>(at)] = frequency;
    }
    return f;
}

// The multiplier full [Bx][By] in the order the columns' pass reads it: blocks of columns
// [Bx][1 << column.shift], digit-reversed along both axes.
template <class T>
std::vector<T> lit_weight(const LitAxis& row, const LitAxis& column,
                          const std::vector<double>& full) {
    const std::vector<int64_t> fx = frequencies(column.n, stages_of(column)),
                               fy = frequencies(row.n, stages_of(row));
    const int64_t lines = int64_t{1} << column.shift, box_x = column.n, box_y = row.n;
    std::vector<T> weight(static_cast<std::size_t>((box_y + lines - 1) / lines * lines * box_x));
    for (int64_t c = 0; c < box_y; ++c) {
        T* block = weight.data() + c / lines * lines * box_x + c % lines;
        for (int64_t at = 0; at < box_x; ++at) {
            const int64_t from = fx[static_cast<std::size_t>(at)] * box_y;
            block[at * lines] = static_cast<T>(
                full[static_cast<std::size_t>(from + fy[static_cast<std::size_t>(c)])]);
        }
    }
    return weight;
}

inline LitRows rows_of(const SlabTables& s) {
    LitRows lit;
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        if (span.end > span.start) {
            lit.first = lit.spans.empty() ? static_cast<int>(x) : lit.first;
            lit.spans.resize(static_cast<std::size_t>(x - lit.first), LitSpan{0, 0});
            lit.spans.push_back({static_cast<int32_t>(span.start), static_cast<int32_t>(span.end)});
        }
    }
    return lit;
}

#endif // ALKALICHI_CPU_LIT_PLAN_H
