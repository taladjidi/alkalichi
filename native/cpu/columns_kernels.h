#ifndef ALKALICHI_CPU_COLUMNS_KERNELS_H
#define ALKALICHI_CPU_COLUMNS_KERNELS_H

#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>

#include "butterflies.h"
#include "columns.h"
#include "lit_plan.h"

// The per-radix kernels of columns.h on SIMD vectors V, compiled once per instruction set.

namespace {

typedef double Vector2 __attribute__((vector_size(2 * sizeof(double))));
typedef double Vector4 __attribute__((vector_size(4 * sizeof(double))));

template <class V> constexpr int LANES = sizeof(V) / sizeof(double);

// A vector as the real type of the butterflies.
template <class V> struct Lane {
    V v;
    Lane() = default;
    AK_INLINE Lane(V a) : v(a) {}
    AK_INLINE Lane(double a) : v(a - V{}) {} // in every lane
    friend AK_INLINE Lane operator+(Lane a, Lane b) { return a.v + b.v; }
    friend AK_INLINE Lane operator-(Lane a, Lane b) { return a.v - b.v; }
    friend AK_INLINE Lane operator*(Lane a, Lane b) { return a.v * b.v; }
    friend AK_INLINE Lane operator-(Lane a) { return -a.v; }
};
template <class V> struct Point {
    Lane<V> x, y;
};

template <class V> AK_INLINE V load(const double* p) {
    V v;
    std::memcpy(&v, p, sizeof(V));
    return v;
}
template <class V> AK_INLINE void store(double* p, V v) { std::memcpy(p, &v, sizeof(V)); }

// LANES columns of a point of a band: real parts, and imaginary BAND_WIDTH further.
template <class V> AK_INLINE Point<V> load_split(const double* p) {
    return {load<V>(p), load<V>(p + BAND_WIDTH)};
}
template <class V> AK_INLINE void store_split(double* p, Point<V> a) {
    store(p, a.x.v);
    store(p + BAND_WIDTH, a.y.v);
}

// Interleaved complex numbers, as in the spectrum.
template <class V> AK_INLINE Point<V> load_complex(const double* p) {
    const V a = load<V>(p), b = load<V>(p + LANES<V>);
    if constexpr (LANES<V> == 2) {
        return {V(__builtin_shufflevector(a, b, 0, 2)), V(__builtin_shufflevector(a, b, 1, 3))};
    } else {
        return {V(__builtin_shufflevector(a, b, 0, 2, 4, 6)),
                V(__builtin_shufflevector(a, b, 1, 3, 5, 7))};
    }
}
template <class V> AK_INLINE void store_complex(double* p, Point<V> a) {
    const V x = a.x.v, y = a.y.v;
    if constexpr (LANES<V> == 2) {
        store(p, V(__builtin_shufflevector(x, y, 0, 2)));
        store(p + LANES<V>, V(__builtin_shufflevector(x, y, 1, 3)));
    } else {
        store(p, V(__builtin_shufflevector(x, y, 0, 4, 1, 5)));
        store(p + LANES<V>, V(__builtin_shufflevector(x, y, 2, 6, 3, 7)));
    }
}

// v[p] times its twiddle (D = -1) or its conjugate (D = 1), p from 1.
template <int R, int D, class V> AK_INLINE void twiddle(Point<V>* v, const double* roots) {
    AK_UNROLL
    for (int p = 1; p < R; ++p) {
        const double x = roots[2 * p - 2], y = roots[2 * p - 1];
        v[p] = mul(v[p], Point<V>{x, D < 0 ? y : -y});
    }
}

// dft<R>, the identity for the stage of radix 1 that only moves a column with a single other stage.
template <int R, int D, class V> AK_INLINE void transform(Point<V>* v) {
    if constexpr (R > 1) {
        dft<R, D>(v);
    }
}

// The inputs of a first stage that can be lit: all of them, or the first half.
template <int R, bool ALL> constexpr int LIT_INPUTS = ALL ? R : (R + 1) / 2;

template <class V, int R, bool ALL>
AK_TARGET void enter(const ColumnPlan& plan, const double* field, int64_t stride, double* band) {
    const int64_t m = plan.stages[0].apart, lit = plan.lit;
    const double* roots = plan.stages[0].roots.data();
    for (int64_t i = 0; i < m; ++i, roots += 2 * (R - 1)) {
        for (int j = 0; j < BAND_WIDTH; j += LANES<V>) {
            Point<V> v[R];
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                const int64_t at = i + q * m;
                v[q] = q < LIT_INPUTS<R, ALL> && at < lit
                           ? load_complex<V>(field + 2 * (at * stride + j))
                           : Point<V>{0.0, 0.0};
            }
            transform<R, -1>(v);
            twiddle<R, -1>(v, roots);
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                store_split(band + (i + q * m) * POINT + j, v[q]);
            }
        }
    }
}

template <class V, int R, bool ALL>
AK_TARGET void leave(const ColumnPlan& plan, const double* band, double* field, int64_t stride) {
    const int64_t m = plan.stages[0].apart, lit = plan.lit;
    const double* roots = plan.stages[0].roots.data();
    for (int64_t i = 0; i < m; ++i, roots += 2 * (R - 1)) {
        for (int j = 0; j < BAND_WIDTH; j += LANES<V>) {
            Point<V> v[R];
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                v[q] = load_split<V>(band + (i + q * m) * POINT + j);
            }
            twiddle<R, 1>(v, roots);
            transform<R, 1>(v);
            AK_UNROLL
            for (int q = 0; q < LIT_INPUTS<R, ALL>; ++q) {
                const int64_t at = i + q * m;
                if (at < lit) {
                    store_complex(field + 2 * (at * stride + j), v[q]);
                }
            }
        }
    }
}

// A stage between the first and the last on one block: forward (D = -1) or back (D = 1).
template <class V, int R, int D> AK_TARGET void between(const ColumnStage& stage, double* block) {
    const int64_t m = stage.apart;
    const double* roots = stage.roots.data();
    for (int64_t i = 0; i < m; ++i, roots += 2 * (R - 1)) {
        for (int j = 0; j < BAND_WIDTH; j += LANES<V>) {
            double* at = block + i * POINT + j;
            Point<V> v[R];
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                v[q] = load_split<V>(at + q * m * POINT);
            }
            if constexpr (D < 0) {
                transform<R, D>(v);
                twiddle<R, D>(v, roots);
            } else {
                twiddle<R, D>(v, roots);
                transform<R, D>(v);
            }
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                store_split(at + q * m * POINT, v[q]);
            }
        }
    }
}

template <class V, int R> AK_TARGET void middle(int64_t count, double* band, const double* weight) {
    for (int64_t c = 0; c < count; ++c, band += R * POINT, weight += R * BAND_WIDTH) {
        for (int j = 0; j < BAND_WIDTH; j += LANES<V>) {
            Point<V> v[R];
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                v[q] = load_split<V>(band + q * POINT + j);
            }
            transform<R, -1>(v);
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                v[q] = scale(v[q], Lane<V>(load<V>(weight + q * BAND_WIDTH + j)));
            }
            transform<R, 1>(v);
            AK_UNROLL
            for (int q = 0; q < R; ++q) {
                store_split(band + q * POINT + j, v[q]);
            }
        }
    }
}

template <class V, int R>
constexpr RadixKernels KERNELS = {{enter<V, R, false>, enter<V, R, true>},
                                  {leave<V, R, false>, leave<V, R, true>},
                                  between<V, R, -1>,
                                  between<V, R, 1>,
                                  middle<V, R>};

// The kernels at their radix: RADICES and 1, the empty first stage of a prime; null elsewhere.
using KernelTable = std::array<const RadixKernels*, RADICES[0] + 1>;
template <class V, std::size_t... I> constexpr KernelTable kernel_table(std::index_sequence<I...>) {
    KernelTable table{};
    table[1] = &KERNELS<V, 1>;
    ((table[RADICES[I]] = &KERNELS<V, RADICES[I]>), ...);
    return table;
}

template <class V> const RadixKernels& kernels_of(int radix) {
    static constexpr KernelTable TABLE =
        kernel_table<V>(std::make_index_sequence<std::size(RADICES)>{});
    return *TABLE[static_cast<std::size_t>(radix)]; // plan_columns gives no radix without kernels
}

} // namespace

#endif // ALKALICHI_CPU_COLUMNS_KERNELS_H
