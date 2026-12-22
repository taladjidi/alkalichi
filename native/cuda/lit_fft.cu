// The fused, pruned convolution of a plane slab (lit_fft.h). Every line is transformed in the
// shared memory of one block, by decimation in frequency forward (natural order in, digit-reversed
// out) and decimation in time back (digit-reversed in, natural out), so nothing is ever reordered:
// the multiplier is stored in the digit-reversed order instead (lit_weight). The columns go from
// and to global memory once, their two transforms and the multiplier in between; the rows off the
// mask are neither read nor written.
#include "lit_fft.h"

#include <cmath>
#include <iterator>

#include "butterflies.h"

namespace {

constexpr int64_t SHARED_BYTES = 48 * 1024; // shared memory of a block at most (CUDA C++ guide)
// Neighbouring lines of a block at most, as a power of two: 2 lines are within 1 % of the fastest
// of 1, 2, 4 and 8 on boxes of 540^2 to 2160^2 (three float2 fields, RTX 3050).
constexpr int ROW_SHIFT = 1, COLUMN_SHIFT = 1;
// The neighbouring lines of one block: `data` is point 0 of line 0, the points `stride` apart, the
// lines `across` apart, `count` of them (the last block's may be fewer than 1 << axis.shift).
template <class C> struct Lines {
    C* data;
    int64_t stride, across;
    int count;
    const LitSpan* spans;  // [count] the points [x, y) of each row on the mask; null on the columns
    LitSpan span;          // the box rows [x, y) of every column
    const Real<C>* weight; // [n][1 << shift] the multiplier, digit-reversed; null on the rows
};

// What a stage does. ENTER: forward from the mask's points in global memory. FORWARD, BACK: in
// shared memory. LEAVE: back to the mask's points. The innermost stage has no twiddles: MIDDLE is
// the last forward, the multiplier and the first back at once, TURN_OUT the last forward into
// global memory, TURN_IN the first back from it.
enum class Step { ENTER, FORWARD, MIDDLE, BACK, LEAVE, TURN_OUT, TURN_IN };

template <Step S>
constexpr bool INNERMOST = S == Step::MIDDLE || S == Step::TURN_IN || S == Step::TURN_OUT;
template <Step S>
constexpr bool FORWARDS =
    S == Step::ENTER || S == Step::FORWARD || S == Step::MIDDLE || S == Step::TURN_OUT;
template <Step S>
constexpr bool BACKWARDS =
    S == Step::BACK || S == Step::LEAVE || S == Step::MIDDLE || S == Step::TURN_IN;

// v[p] *= exp(i D 2 pi p step / n), from the n roots exp(-2 pi i k / n).
template <int R, int D, class C>
__device__ __forceinline__ void twiddle(C* v, const C* roots, int step) {
#pragma unroll
    for (int p = 1; p < R; ++p) {
        C w = roots[p * step];
        if constexpr (D > 0) {
            w.y = -w.y;
        }
        v[p] = mul(v[p], w);
    }
}

// Whether point `at` of line `line` is one the transforms enter from and leave to.
template <class C> __device__ __forceinline__ bool lit(const Lines<C>& g, int line, int at) {
    const LitSpan span = g.spans != nullptr ? g.spans[line] : g.span;
    return static_cast<unsigned>(at - span.x) < static_cast<unsigned>(span.y - span.x);
}

// One stage of radix R over the block's lines, the points of a butterfly m apart, shared between
// the block's threads.
template <int R, Step S, class C>
__device__ void stage(const LitAxis& axis, int m, const C* roots, C* shared, const Lines<C>& g) {
    const int count = axis.n / R << axis.shift, last_line = (1 << axis.shift) - 1;
    const int step = axis.n / (m * R);
    const unsigned inverse = 0xffffffffU / static_cast<unsigned>(m) + 1U; // i / m by __umulhi
    for (int b = threadIdx.x; b < count; b += blockDim.x) {
        const int line = b & last_line, i = b >> axis.shift;
        if (line >= g.count) {
            continue;
        }
        const int group =
            INNERMOST<S> ? i : static_cast<int>(__umulhi(static_cast<unsigned>(i), inverse));
        const int k = INNERMOST<S> ? 0 : i - group * m, base = group * m * R + k;
        C* data = g.data + line * g.across;
        C v[R];
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const int at = base + q * m;
            if constexpr (S == Step::ENTER) {
                v[q] = lit(g, line, at) ? data[at * g.stride] : C{0, 0};
            } else if constexpr (S == Step::TURN_IN) {
                v[q] = data[at * g.stride];
            } else {
                v[q] = shared[(at << axis.shift) + line];
            }
        }
        if constexpr (FORWARDS<S>) {
            dft<R, -1>(v);
        }
        if constexpr (S == Step::ENTER || S == Step::FORWARD) {
            twiddle<R, -1>(v, roots, k * step);
        }
        if constexpr (S == Step::MIDDLE) {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                v[q] = scale(v[q], g.weight[((base + q) << axis.shift) + line]);
            }
        }
        if constexpr (S == Step::BACK || S == Step::LEAVE) {
            twiddle<R, 1>(v, roots, k * step);
        }
        if constexpr (BACKWARDS<S>) {
            dft<R, 1>(v);
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const int at = base + q * m;
            if constexpr (S == Step::LEAVE) {
                if (lit(g, line, at)) {
                    data[at * g.stride] = v[q];
                }
            } else if constexpr (S == Step::TURN_OUT) {
                data[at * g.stride] = v[q];
            } else {
                shared[(at << axis.shift) + line] = v[q];
            }
        }
    }
}

// The stage of radix `radix`, one of RADICES.
template <Step S, class C>
__device__ void any_stage(int radix, const LitAxis& axis, int m, const C* roots, C* shared,
                          const Lines<C>& g) {
    switch (radix) {
    case 2:
        return stage<2, S>(axis, m, roots, shared, g);
    case 3:
        return stage<3, S>(axis, m, roots, shared, g);
    case 4:
        return stage<4, S>(axis, m, roots, shared, g);
    case 5:
        return stage<5, S>(axis, m, roots, shared, g);
    case 6:
        return stage<6, S>(axis, m, roots, shared, g);
    case 8:
        return stage<8, S>(axis, m, roots, shared, g);
    case 9:
        return stage<9, S>(axis, m, roots, shared, g);
    case 10:
        return stage<10, S>(axis, m, roots, shared, g);
    case 12:
        return stage<12, S>(axis, m, roots, shared, g);
    case 15:
        return stage<15, S>(axis, m, roots, shared, g);
    default:
        return stage<RADICES[0], S>(axis, m, roots, shared, g);
    }
}

// Every stage but the innermost, forward, each followed by a barrier.
template <class C>
__device__ void enter(const LitAxis& axis, const C* roots, C* shared, const Lines<C>& g) {
    int m = axis.n / axis.radix[0];
    any_stage<Step::ENTER>(axis.radix[0], axis, m, roots, shared, g);
    __syncthreads();
    for (int s = 1; s + 1 < axis.stages; ++s) {
        m /= axis.radix[s];
        any_stage<Step::FORWARD>(axis.radix[s], axis, m, roots, shared, g);
        __syncthreads();
    }
}

// Their inverses in the opposite order, each after a barrier.
template <class C>
__device__ void leave(const LitAxis& axis, const C* roots, C* shared, const Lines<C>& g) {
    int m = axis.radix[axis.stages - 1];
    for (int s = axis.stages - 2; s >= 1; --s) {
        __syncthreads();
        any_stage<Step::BACK>(axis.radix[s], axis, m, roots, shared, g);
        m *= axis.radix[s];
    }
    __syncthreads();
    any_stage<Step::LEAVE>(axis.radix[0], axis, m, roots, shared, g);
}

// The rows' transforms, forward or back: grid (blocks of rows, fields), box [fields][Bx][By].
template <bool FORWARD, class C>
__global__ void rows_kernel(LitAxis axis, const C* roots, const LitSpan* spans, int64_t box_x,
                            int first, int rows, C* box) {
    extern __shared__ __align__(16) char bytes[];
    C* shared = reinterpret_cast<C*>(bytes);
    const int lines = 1 << axis.shift, r = static_cast<int>(blockIdx.x) * lines;
    C* data = box + (blockIdx.y * box_x + first + r) * axis.n;
    const Lines<C> g{data, 1, axis.n, min(lines, rows - r), spans + r, {}, nullptr};
    const int innermost = axis.radix[axis.stages - 1];
    if constexpr (FORWARD) {
        enter(axis, roots, shared, g);
        any_stage<Step::TURN_OUT>(innermost, axis, 1, roots, shared, g);
    } else {
        any_stage<Step::TURN_IN>(innermost, axis, 1, roots, shared, g);
        leave(axis, roots, shared, g);
    }
}

// The columns' transforms forward, the multiplier and the transforms back: grid (blocks of columns,
// fields).
template <class C>
__global__ void columns_kernel(LitAxis axis, const C* roots, const Real<C>* weight, int64_t box_y,
                               int first, int rows, C* box) {
    extern __shared__ __align__(16) char bytes[];
    C* shared = reinterpret_cast<C*>(bytes);
    const int64_t lines = int64_t{1} << axis.shift, c = blockIdx.x * lines;
    C* data = box + blockIdx.y * axis.n * box_y + c;
    const int count = static_cast<int>(min(lines, box_y - c));
    const Lines<C> g{data, box_y, 1, count, nullptr, {first, first + rows}, weight + c * axis.n};
    enter(axis, roots, shared, g);
    any_stage<Step::MIDDLE>(axis.radix[axis.stages - 1], axis, 1, roots, shared, g);
    leave(axis, roots, shared, g);
}

// exp(-2 pi i k / n), k < n, on the device.
template <class T> Device<Complex<T>> roots(int n) {
    std::vector<Complex<T>> w(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        const double angle = -TWO_PI * k / n;
        w[static_cast<std::size_t>(k)] = {static_cast<T>(std::cos(angle)),
                                          static_cast<T>(std::sin(angle))};
    }
    return device_copy(w.data(), n, nullptr);
}

// The shared memory of a block of an axis's kernels.
template <class T> std::size_t shared_bytes(const LitAxis& axis) {
    return (static_cast<std::size_t>(axis.n) << axis.shift) * sizeof(Complex<T>);
}

unsigned line_blocks(const LitAxis& axis, int64_t lines) {
    return static_cast<unsigned>((lines + (int64_t{1} << axis.shift) - 1) >> axis.shift);
}

} // namespace

template <class T>
std::optional<LitTransform<T>> make_lit(const SlabTables& s, const std::vector<double>& full) {
    const auto size = static_cast<int64_t>(sizeof(Complex<T>));
    const std::optional<LitAxis> row = plan_axis(s.box_y, ROW_SHIFT, size, SHARED_BYTES);
    const std::optional<LitAxis> column = plan_axis(s.box_x, COLUMN_SHIFT, size, SHARED_BYTES);
    if (!row.has_value() || !column.has_value() || s.pixels == 0) { // no pixel: no row to launch
        return std::nullopt;
    }
    const LitRows lit_rows = rows_of(s);
    const std::vector<T> weight = lit_weight<T>(*row, *column, full);
    LitTransform<T> lit;
    lit.row = *row;
    lit.column = *column;
    lit.first = lit_rows.first;
    lit.rows = static_cast<int>(std::ssize(lit_rows.spans));
    lit.spans = device_copy(lit_rows.spans.data(), std::ssize(lit_rows.spans), nullptr);
    lit.row_roots = roots<T>(row->n);
    lit.column_roots = roots<T>(column->n);
    lit.weight = device_copy(weight.data(), std::ssize(weight), nullptr);
    return lit;
}

template <class T>
void convolve_lit(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields,
                  Complex<T>* box) {
    const LitAxis &row = lit.row, &column = lit.column;
    const auto depth = static_cast<unsigned>(fields);
    const dim3 rows(line_blocks(row, lit.rows), depth), columns(line_blocks(column, row.n), depth);
    const std::size_t shared = shared_bytes<T>(row);
    rows_kernel<true><<<rows, THREADS, shared, stream>>>(row, lit.row_roots.get(), lit.spans.get(),
                                                         column.n, lit.first, lit.rows, box);
    columns_kernel<<<columns, THREADS, shared_bytes<T>(column), stream>>>(
        column, lit.column_roots.get(), lit.weight.get(), row.n, lit.first, lit.rows, box);
    rows_kernel<false><<<rows, THREADS, shared, stream>>>(row, lit.row_roots.get(), lit.spans.get(),
                                                          column.n, lit.first, lit.rows, box);
    check_launch();
}

// The instances slab.cu and pixels.cu use.
template std::optional<LitTransform<double>> make_lit<double>(const SlabTables&,
                                                              const std::vector<double>&);
template std::optional<LitTransform<float>> make_lit<float>(const SlabTables&,
                                                            const std::vector<double>&);
template void convolve_lit<double>(const LitTransform<double>&, cudaStream_t, int64_t, double2*);
template void convolve_lit<float>(const LitTransform<float>&, cudaStream_t, int64_t, float2*);
