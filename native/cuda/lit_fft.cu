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
// The lines of one block: `data` is point 0 of line 0, the points `stride` apart, the lines
// `across` apart, `count` of them (the last block's may be fewer than 1 << axis.shift).
template <class C> struct Lines {
    C* data;
    int64_t stride, across;
    int count;
    const LitSpan* spans;  // [count] the points [x, y) of each row on the mask; null on the columns
    LitSpan span;          // the box rows [x, y) of every column
    const Real<C>* weight; // [n][1 << shift] the multiplier, digit-reversed; null on the rows
};

// The columns of ky (line 0) and -ky (line 1, conjugated in shared memory: at kx it is conj z(-k)),
// one column twice when ky = -ky (across = 0; line 1 is then not written).
template <class C> struct PairLines : Lines<C> {
    const Real<C>*real, *imaginary; // [n] the multipliers of the field's two components
};

// What a stage does. ENTER: forward from the mask's points in global memory. FORWARD, BACK: in
// shared memory. LEAVE: back to the mask's points. The innermost stage has no twiddles: MIDDLE is
// the last forward, the multiplier and the first back at once, MIX the same on a PairLines,
// TURN_OUT the last forward into global memory, TURN_IN the first back from it.
enum class Step { ENTER, FORWARD, MIDDLE, MIX, BACK, LEAVE, TURN_OUT, TURN_IN };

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

// Point `at` of line `line` as ENTER reads it, 0 off the mask.
template <class C>
__device__ __forceinline__ C entered(const Lines<C>& g, const C* data, int line, int at) {
    return lit(g, line, at) ? data[at * g.stride] : C{0, 0};
}

template <class C>
__device__ __forceinline__ C entered(const PairLines<C>& g, const C* data, int line, int at) {
    const C z = lit(g, line, at) ? data[at * g.stride] : C{0, 0};
    return {z.x, line == 0 ? z.y : -z.y};
}

// Whether LEAVE writes point `at` of line `line`, and what for the transform's z.
template <class C> __device__ __forceinline__ bool leaves(const Lines<C>& g, int line, int at) {
    return lit(g, line, at);
}

template <class C> __device__ __forceinline__ bool leaves(const PairLines<C>& g, int line, int at) {
    return (line == 0 || g.across != 0) && lit(g, line, at);
}

template <class C> __device__ __forceinline__ C left(const Lines<C>&, int, C z) { return z; }

template <class C> __device__ __forceinline__ C left(const PairLines<C>&, int line, C z) {
    return {z.x, line == 0 ? z.y : -z.y};
}

// Step MIX: MIDDLE of both lines at once.
template <int R, class C>
__device__ void mix_stage(const LitAxis& axis, C* shared, const PairLines<C>& g) {
    for (int b = threadIdx.x; b < axis.n / R; b += blockDim.x) {
        C z[R], w[R];
#pragma unroll
        for (int q = 0; q < R; ++q) {
            z[q] = shared[2 * (b * R + q)];
            w[q] = shared[2 * (b * R + q) + 1];
        }
        dft<R, -1>(z);
        dft<R, -1>(w);
#pragma unroll
        for (int q = 0; q < R; ++q) {
            mix(z[q], w[q], g.real[b * R + q], g.imaginary[b * R + q]);
        }
        dft<R, 1>(z);
        dft<R, 1>(w);
#pragma unroll
        for (int q = 0; q < R; ++q) {
            shared[2 * (b * R + q)] = z[q];
            shared[2 * (b * R + q) + 1] = w[q];
        }
    }
}

// One stage of radix R over the block's lines (G: Lines or PairLines), the points of a butterfly m
// apart, shared between the block's threads.
template <int R, Step S, class C, class G>
__device__ void stage(const LitAxis& axis, int m, const C* roots, C* shared, const G& g) {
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
                v[q] = entered(g, data, line, at);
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
                if (leaves(g, line, at)) {
                    data[at * g.stride] = left(g, line, v[q]);
                }
            } else if constexpr (S == Step::TURN_OUT) {
                data[at * g.stride] = v[q];
            } else {
                shared[(at << axis.shift) + line] = v[q];
            }
        }
    }
}

// The step of radix R: `stage`, or mix_stage.
template <int R, Step S, class C, class G>
__device__ void step_of(const LitAxis& axis, int m, const C* roots, C* shared, const G& g) {
    if constexpr (S == Step::MIX) {
        mix_stage<R>(axis, shared, g);
    } else {
        stage<R, S>(axis, m, roots, shared, g);
    }
}

// The stage of radix `radix`, one of RADICES.
template <Step S, class C, class G>
__device__ void any_stage(int radix, const LitAxis& axis, int m, const C* roots, C* shared,
                          const G& g) {
    switch (radix) {
    case 2:
        return step_of<2, S>(axis, m, roots, shared, g);
    case 3:
        return step_of<3, S>(axis, m, roots, shared, g);
    case 4:
        return step_of<4, S>(axis, m, roots, shared, g);
    case 5:
        return step_of<5, S>(axis, m, roots, shared, g);
    case 6:
        return step_of<6, S>(axis, m, roots, shared, g);
    case 8:
        return step_of<8, S>(axis, m, roots, shared, g);
    case 9:
        return step_of<9, S>(axis, m, roots, shared, g);
    case 10:
        return step_of<10, S>(axis, m, roots, shared, g);
    case 12:
        return step_of<12, S>(axis, m, roots, shared, g);
    case 15:
        return step_of<15, S>(axis, m, roots, shared, g);
    default:
        return step_of<RADICES[0], S>(axis, m, roots, shared, g);
    }
}

// Every stage but the innermost, forward, each followed by a barrier.
template <class C, class G>
__device__ void enter(const LitAxis& axis, const C* roots, C* shared, const G& g) {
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
template <class C, class G>
__device__ void leave(const LitAxis& axis, const C* roots, C* shared, const G& g) {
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

// columns_kernel on a reduced slab: grid (pairs of columns, fields).
template <class C>
__global__ void pairs_kernel(LitAxis axis, const C* roots, const int2* columns, const int2* packed,
                             const Real<C>* weight, int64_t box_y, int first, int rows, C* box) {
    extern __shared__ __align__(16) char bytes[];
    C* shared = reinterpret_cast<C*>(bytes);
    const int64_t pairs = gridDim.x, p = blockIdx.x;
    const int2 line = columns[p], level = packed[blockIdx.y];
    C* data = box + blockIdx.y * axis.n * box_y + line.x;
    const PairLines<C> g{{data, box_y, line.y - line.x, 2, nullptr, {first, first + rows}, nullptr},
                         weight + (level.x * pairs + p) * axis.n,
                         weight + (level.y * pairs + p) * axis.n};
    enter(axis, roots, shared, g);
    any_stage<Step::MIX>(axis.radix[axis.stages - 1], axis, 1, roots, shared, g);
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

// The pairs of columns of a reduced slab and its levels' multipliers in their order: by the column
// of ky <= By / 2, so that neighbouring blocks read neighbouring columns.
template <class T>
LitLevels<T> make_levels(const SlabTables& s, const LitAxis& row, const LitAxis& column) {
    const std::vector<int64_t> fx = frequencies(column.n, stages_of(column)),
                               fy = frequencies(row.n, stages_of(row));
    std::vector<int> column_of(static_cast<std::size_t>(row.n));
    for (int c = 0; c < row.n; ++c) {
        column_of[static_cast<std::size_t>(fy[static_cast<std::size_t>(c)])] = c;
    }
    std::vector<int2> pairs;
    std::vector<T> weight(static_cast<std::size_t>(s.reduced.n_levels * s.half * s.box_x));
    for (int c = 0; c < row.n; ++c) {
        const int64_t ky = fy[static_cast<std::size_t>(c)];
        if (ky >= s.half) {
            continue; // the other column of its pair
        }
        const int64_t p = std::ssize(pairs);
        pairs.push_back({c, column_of[static_cast<std::size_t>((row.n - ky) % row.n)]});
        for (int64_t l = 0; l < s.reduced.n_levels; ++l) {
            const double* from = s.reduced.multiplier.data() + l * s.box_x * s.half + ky;
            T* to = weight.data() + (l * s.half + p) * s.box_x;
            for (int64_t at = 0; at < s.box_x; ++at) {
                to[at] = static_cast<T>(from[fx[static_cast<std::size_t>(at)] * s.half]);
            }
        }
    }
    LitLevels<T> levels;
    levels.pairs = static_cast<int>(pairs.size());
    levels.columns = device_copy(pairs.data(), std::ssize(pairs), nullptr);
    levels.weight = device_copy(weight.data(), std::ssize(weight), nullptr);
    return levels;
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
    const bool reduced = s.reduced.n_levels > 0;
    if (reduced && column->shift == 0) {
        return std::nullopt;
    }
    const LitRows lit_rows = rows_of(s);
    LitTransform<T> lit;
    lit.row = *row;
    lit.column = *column;
    lit.first = lit_rows.first;
    lit.rows = static_cast<int>(std::ssize(lit_rows.spans));
    lit.spans = device_copy(lit_rows.spans.data(), std::ssize(lit_rows.spans), nullptr);
    lit.row_roots = roots<T>(row->n);
    lit.column_roots = roots<T>(column->n);
    if (!full.empty()) {
        const std::vector<T> weight = lit_weight<T>(*row, *column, full);
        lit.weight = device_copy(weight.data(), std::ssize(weight), nullptr);
    }
    if (reduced) {
        lit.levels = make_levels<T>(s, *row, *column);
    }
    return lit;
}

namespace {

// The rows' pass of both convolutions, forward or back.
template <bool FORWARD, class T>
void launch_rows(const LitTransform<T>& lit, cudaStream_t stream, unsigned depth, Complex<T>* box) {
    const LitAxis& row = lit.row;
    const dim3 grid(line_blocks(row, lit.rows), depth);
    rows_kernel<FORWARD><<<grid, THREADS, shared_bytes<T>(row), stream>>>(
        row, lit.row_roots.get(), lit.spans.get(), lit.column.n, lit.first, lit.rows, box);
}

} // namespace

template <class T>
void convolve_lit(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields,
                  Complex<T>* box) {
    const LitAxis& column = lit.column;
    const auto depth = static_cast<unsigned>(fields);
    const dim3 grid(line_blocks(column, lit.row.n), depth);
    launch_rows<true>(lit, stream, depth, box);
    columns_kernel<<<grid, THREADS, shared_bytes<T>(column), stream>>>(
        column, lit.column_roots.get(), lit.weight.get(), lit.row.n, lit.first, lit.rows, box);
    launch_rows<false>(lit, stream, depth, box);
    check_launch();
}

template <class T>
void convolve_levels(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields,
                     const int2* packed, Complex<T>* box) {
    const LitAxis& column = lit.column;
    const auto depth = static_cast<unsigned>(fields);
    const dim3 grid(static_cast<unsigned>(lit.levels.pairs), depth);
    launch_rows<true>(lit, stream, depth, box);
    pairs_kernel<<<grid, THREADS, shared_bytes<T>(column), stream>>>(
        column, lit.column_roots.get(), lit.levels.columns.get(), packed, lit.levels.weight.get(),
        lit.row.n, lit.first, lit.rows, box);
    launch_rows<false>(lit, stream, depth, box);
    check_launch();
}

// The instances slab.cu and pixels.cu use.
template std::optional<LitTransform<double>> make_lit<double>(const SlabTables&,
                                                              const std::vector<double>&);
template std::optional<LitTransform<float>> make_lit<float>(const SlabTables&,
                                                            const std::vector<double>&);
template void convolve_lit<double>(const LitTransform<double>&, cudaStream_t, int64_t, double2*);
template void convolve_lit<float>(const LitTransform<float>&, cudaStream_t, int64_t, float2*);
template void convolve_levels<double>(const LitTransform<double>&, cudaStream_t, int64_t,
                                      const int2*, double2*);
template void convolve_levels<float>(const LitTransform<float>&, cudaStream_t, int64_t, const int2*,
                                     float2*);
