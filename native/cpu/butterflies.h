#ifndef ALKALICHI_CPU_BUTTERFLIES_H
#define ALKALICHI_CPU_BUTTERFLIES_H

#include <numbers>
#include <utility>

#include "host_device.h"

// The small transforms dft<R> (R of lit_plan.h RADICES) of the pruned convolutions, compiled for
// CUDA (lit_fft.cu) and for the CPU (columns_kernels.h). A complex number C has members x and y of
// one real type, a scalar or a SIMD vector, constructible from double.

namespace {

constexpr double TWO_PI = 2.0 * std::numbers::pi;
constexpr int SERIES_TERMS = 40; // of the Taylor series below: beyond a double's rounding at pi / 4

// cos (term = 1, next = 1) or sin (term = x, next = 2) of x in [0, pi / 4].
constexpr double series(double x, double term, int next) {
    double sum = 0.0;
    for (int i = next; i < SERIES_TERMS; i += 2) {
        sum += term;
        term *= -x * x / (i * (i + 1));
    }
    return sum;
}

// cos(2 pi k / n), 0 <= k <= n.
constexpr double cos_turn(int k, int n) {
    if (2 * k > n) {
        return cos_turn(n - k, n);
    } else if (4 * k > n) {
        return -cos_turn(n - 2 * k, 2 * n);
    } else if (8 * k > n) {
        const double x = TWO_PI * (n - 4 * k) / (4.0 * n);
        return series(x, x, 2);
    } else {
        return series(TWO_PI * k / n, 1.0, 1);
    }
}

// sin(2 pi k / n) = cos(2 pi (k / n - 1 / 4)).
constexpr double sin_turn(int k, int n) {
    return 4 * k >= n ? cos_turn(4 * k - n, 4 * n) : cos_turn(n - 4 * k, 4 * n);
}

template <int K, int N> constexpr double COS = cos_turn(K, N);
template <int K, int N> constexpr double SIN = sin_turn(K, N);

template <class C> using Real = decltype(C::x);

template <class C> AK_INLINE C add(C a, C b) { return {a.x + b.x, a.y + b.y}; }
template <class C> AK_INLINE C sub(C a, C b) { return {a.x - b.x, a.y - b.y}; }
template <class C> AK_INLINE C scale(C a, Real<C> s) { return {a.x * s, a.y * s}; }
template <class C> AK_INLINE C mul(C a, C b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// a exp(i D pi / 2): D = -1 forward, 1 back, here and below.
template <int D, class C> AK_INLINE C turn(C a) {
    if constexpr (D < 0) {
        return {a.y, -a.x};
    } else {
        return {-a.y, a.x};
    }
}

// a exp(i D 2 pi K / N).
template <int K, int N, int D, class C> AK_INLINE C times_root(C a) {
    using T = Real<C>;
    if constexpr (K == 0) {
        return a;
    } else if constexpr (4 * K == N) {
        return turn<D>(a);
    } else if constexpr (8 * K == N) {
        return scale(add(a, turn<D>(a)), T(COS<1, 8>));
    } else {
        return mul(a, C{T(COS<K, N>), T(D * SIN<K, N>)});
    }
}

// The unnormalised transform of v[0 .. R) in place, natural order in and out.
template <int R, int D, class C> AK_INLINE void dft(C* v);

template <int D, class C> AK_INLINE void dft2(C* v) {
    const C a = v[0];
    v[0] = add(a, v[1]);
    v[1] = sub(a, v[1]);
}

template <int D, class C> AK_INLINE void dft3(C* v) {
    using T = Real<C>;
    const C s = add(v[1], v[2]), d = turn<D>(scale(sub(v[1], v[2]), T(SIN<1, 3>)));
    const C m = sub(v[0], scale(s, T(0.5)));
    v[0] = add(v[0], s);
    v[1] = add(m, d);
    v[2] = sub(m, d);
}

template <int D, class C> AK_INLINE void dft4(C* v) {
    const C a = add(v[0], v[2]), b = sub(v[0], v[2]), c = add(v[1], v[3]);
    const C d = turn<D>(sub(v[1], v[3]));
    v[0] = add(a, c);
    v[1] = add(b, d);
    v[2] = sub(a, c);
    v[3] = sub(b, d);
}

template <int D, class C> AK_INLINE void dft5(C* v) {
    using T = Real<C>;
    const T c1 = T(COS<1, 5>), c2 = T(COS<2, 5>), s1 = T(SIN<1, 5>), s2 = T(SIN<2, 5>);
    const C a = add(v[1], v[4]), b = add(v[2], v[3]), c = sub(v[1], v[4]), d = sub(v[2], v[3]);
    const C p = add(v[0], add(scale(a, c1), scale(b, c2)));
    const C q = add(v[0], add(scale(a, c2), scale(b, c1)));
    const C r = turn<D>(add(scale(c, s1), scale(d, s2)));
    const C s = turn<D>(sub(scale(c, s2), scale(d, s1)));
    v[0] = add(v[0], add(a, b));
    v[1] = add(p, r);
    v[2] = add(q, s);
    v[3] = sub(q, s);
    v[4] = sub(p, r);
}

// Column n2 of dft_composite: the A-point transform of v[n1 B + n2], twiddled, in u[k1 B + n2].
template <int A, int B, int D, int N2, class C, int... K>
AK_INLINE void composite_column(const C* v, C* u, std::integer_sequence<int, K...>) {
    C t[A] = {v[K * B + N2]...};
    dft<A, D>(t);
    ((u[K * B + N2] = times_root<K * N2, A * B, D>(t[K])), ...);
}

template <int A, int B, int D, class C, int... N2>
AK_INLINE void composite_columns(const C* v, C* u, std::integer_sequence<int, N2...>) {
    (composite_column<A, B, D, N2>(v, u, std::make_integer_sequence<int, A>{}), ...);
}

// dft<A B> from A-point and B-point transforms (Cooley-Tukey), its roots compile-time constants.
template <int A, int B, int D, class C> AK_INLINE void dft_composite(C* v) {
    C u[A * B];
    composite_columns<A, B, D>(v, u, std::make_integer_sequence<int, B>{});
    AK_UNROLL
    for (int k = 0; k < A; ++k) {
        dft<B, D>(u + k * B);
        AK_UNROLL
        for (int l = 0; l < B; ++l) {
            v[k + A * l] = u[k * B + l];
        }
    }
}

template <int R, int D, class C> AK_INLINE void dft(C* v) {
    if constexpr (R == 2) {
        dft2<D>(v);
    } else if constexpr (R == 3) {
        dft3<D>(v);
    } else if constexpr (R == 4) {
        dft4<D>(v);
    } else if constexpr (R == 5) {
        dft5<D>(v);
    } else if constexpr (R % 4 == 0) {
        dft_composite<4, R / 4, D>(v); // 8, 12, 16
    } else if constexpr (R % 3 == 0) {
        dft_composite<3, R / 3, D>(v); // 6, 9, 15
    } else {
        dft_composite<2, R / 2, D>(v); // 10
    }
}

} // namespace

#endif // ALKALICHI_CPU_BUTTERFLIES_H
