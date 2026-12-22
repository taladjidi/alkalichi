// The convolution of a plane slab's box [fields][COLUMN_N][ROW_N] in three passes that touch only
// the rows of the mask (native/metal/lit_fft.cpp): rows_forward transforms those rows, columns
// takes each column forward, times the multiplier, and back, rows_back returns the rows. Values off
// the mask are neither read nor written back. The forward stages leave the frequencies in
// digit-reversed order, the order of the multiplier (native/cpu/lit_plan.h lit_weight), and the
// stages back start from it: no pass reorders. A threadgroup holds LINES neighbouring lines in
// threadgroup memory [N][LINES]. The host prepends the defines ROW_N, ROW_LINES and ROW_RADICES
// (the transforms along a box row), COLUMN_N, COLUMN_LINES and COLUMN_RADICES, LIT_THREADS (threads
// of a group), RADIX_MAX and ROOTS_TABLE (float2 literals [RADIX_MAX + 1][RADIX_MAX]), and compiles
// with fast math off.
#include <metal_stdlib>
using namespace metal;

constant float2 ROOTS[RADIX_MAX + 1][RADIX_MAX] = ROOTS_TABLE; // exp(-2 pi i k / n) at [n][k]

struct Lit {
    int first, rows; // box rows from the first to the last with a mask (lit_plan.h LitRows)
};

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// a exp(i D pi / 2), D = -1 forward, 1 back.
template <int D> inline float2 turn(float2 a) {
    return D < 0 ? float2(a.y, -a.x) : float2(-a.y, a.x);
}
template <int D> inline float2 root(int k, int n) {
    const float2 w = ROOTS[n][k];
    return D < 0 ? w : float2(w.x, -w.y);
}

// Dft<A B> from A-point and B-point transforms (Cooley-Tukey).
template <int R, int D> struct Dft {
    static void run(thread float2* v) {
        const int A = R % 4 == 0 ? 4 : R % 3 == 0 ? 3 : 2, B = R / A;
        float2 u[A * B];
#pragma clang loop unroll(full)
        for (int l = 0; l < B; ++l) {
            float2 t[A];
#pragma clang loop unroll(full)
            for (int k = 0; k < A; ++k) {
                t[k] = v[k * B + l];
            }
            Dft<A, D>::run(t);
#pragma clang loop unroll(full)
            for (int k = 0; k < A; ++k) {
                u[k * B + l] = k * l == 0 ? t[k] : cmul(t[k], root<D>(k * l, A * B));
            }
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < A; ++k) {
            Dft<B, D>::run(u + k * B);
#pragma clang loop unroll(full)
            for (int l = 0; l < B; ++l) {
                v[k + A * l] = u[k * B + l];
            }
        }
    }
};

template <int D> struct Dft<2, D> {
    static void run(thread float2* v) {
        const float2 a = v[0];
        v[0] = a + v[1];
        v[1] = a - v[1];
    }
};
template <int D> struct Dft<3, D> {
    static void run(thread float2* v) {
        const float2 s = v[1] + v[2], d = turn<D>((v[1] - v[2]) * -ROOTS[3][1].y);
        const float2 m = v[0] - 0.5f * s;
        v[0] += s;
        v[1] = m + d;
        v[2] = m - d;
    }
};
template <int D> struct Dft<4, D> {
    static void run(thread float2* v) {
        const float2 a = v[0] + v[2], b = v[0] - v[2], c = v[1] + v[3];
        const float2 d = turn<D>(v[1] - v[3]);
        v[0] = a + c;
        v[1] = b + d;
        v[2] = a - c;
        v[3] = b - d;
    }
};
template <int D> struct Dft<5, D> {
    static void run(thread float2* v) {
        const float c1 = ROOTS[5][1].x, c2 = ROOTS[5][2].x;
        const float s1 = -ROOTS[5][1].y, s2 = -ROOTS[5][2].y;
        const float2 a = v[1] + v[4], b = v[2] + v[3], c = v[1] - v[4], d = v[2] - v[3];
        const float2 p = v[0] + (a * c1 + b * c2), q = v[0] + (a * c2 + b * c1);
        const float2 r = turn<D>(c * s1 + d * s2), s = turn<D>(c * s2 - d * s1);
        v[0] += a + b;
        v[1] = p + r;
        v[2] = q + s;
        v[3] = q - s;
        v[4] = p - r;
    }
};

// The neighbouring lines of one threadgroup.
struct Lines {
    device float2* data;
    int stride, across, count;
    device const int2* spans;   // [count] of the rows
    int2 span;                  // of every column
    device const float* weight; // [N][LINES] of the columns
};

// What a stage does: ENTER reads the box and LEAVE writes it, on the mask, at the outermost stages;
// FORWARD and BACK stay in threadgroup memory. Innermost, MIDDLE multiplies a column between its
// two directions, TURN_OUT ends a forward row in the box, TURN_IN starts a row back from it.
enum Step { ENTER, FORWARD, MIDDLE, BACK, LEAVE, TURN_OUT, TURN_IN };

// Whether point `at` of the line is on the mask (a column: on one of its rows).
template <bool ROWS> inline bool lit(thread const Lines& g, int line, int at) {
    const int2 span = ROWS ? g.spans[line] : g.span;
    return uint(at - span.x) < uint(span.y - span.x);
}

// One stage of radix R, the points of a butterfly M apart.
template <int R, int M, int N, int LINES, Step S, bool ROWS>
inline void stage(device const float2* roots, threadgroup float2* shared, thread const Lines& g,
                  int thread_id) {
    const bool innermost = S == MIDDLE || S == TURN_IN || S == TURN_OUT;
    for (int b = thread_id; b < N / R * LINES; b += LIT_THREADS) {
        const int line = b % LINES, i = b / LINES;
        if (line >= g.count) {
            continue;
        }
        const int k = innermost ? 0 : i % M, base = innermost ? i * R : i / M * M * R + k;
        device float2* data = g.data + line * g.across;
        float2 v[R];
#pragma clang loop unroll(full)
        for (int q = 0; q < R; ++q) {
            const int at = base + q * M;
            if (S == ENTER) {
                v[q] = lit<ROWS>(g, line, at) ? data[at * g.stride] : float2(0.0f);
            } else if (S == TURN_IN) {
                v[q] = data[at * g.stride];
            } else {
                v[q] = shared[at * LINES + line];
            }
        }
        if (S == ENTER || S == FORWARD || S == MIDDLE || S == TURN_OUT) {
            Dft<R, -1>::run(v);
        }
        if (S == ENTER || S == FORWARD) {
#pragma clang loop unroll(full)
            for (int p = 1; p < R; ++p) {
                v[p] = cmul(v[p], roots[p * k * (N / (M * R))]);
            }
        }
        if (S == MIDDLE) {
#pragma clang loop unroll(full)
            for (int q = 0; q < R; ++q) {
                v[q] *= g.weight[(base + q) * LINES + line];
            }
        }
        if (S == BACK || S == LEAVE) {
#pragma clang loop unroll(full)
            for (int p = 1; p < R; ++p) {
                const float2 w = roots[p * k * (N / (M * R))];
                v[p] = cmul(v[p], float2(w.x, -w.y));
            }
        }
        if (S == BACK || S == LEAVE || S == MIDDLE || S == TURN_IN) {
            Dft<R, 1>::run(v);
        }
#pragma clang loop unroll(full)
        for (int q = 0; q < R; ++q) {
            const int at = base + q * M;
            if (S == LEAVE) {
                if (lit<ROWS>(g, line, at)) {
                    data[at * g.stride] = v[q];
                }
            } else if (S == TURN_OUT) {
                data[at * g.stride] = v[q];
            } else {
                shared[at * LINES + line] = v[q];
            }
        }
    }
}

inline void sync() { threadgroup_barrier(mem_flags::mem_threadgroup); }

// The stages of radices R, Rest... on sub-lines of M points: forward to INNER = TURN_OUT, back from
// TURN_IN, or both around MIDDLE.
template <int M, int N, int LINES, bool ROWS, Step INNER, int R, int... Rest> struct Stages {
    static void run(device const float2* roots, threadgroup float2* shared, thread const Lines& g,
                    int t) {
        if (INNER != TURN_IN) {
            if (M == N) {
                stage<R, M / R, N, LINES, ENTER, ROWS>(roots, shared, g, t);
            } else {
                stage<R, M / R, N, LINES, FORWARD, ROWS>(roots, shared, g, t);
            }
            sync();
        }
        Stages<M / R, N, LINES, ROWS, INNER, Rest...>::run(roots, shared, g, t);
        if (INNER != TURN_OUT) {
            sync();
            if (M == N) {
                stage<R, M / R, N, LINES, LEAVE, ROWS>(roots, shared, g, t);
            } else {
                stage<R, M / R, N, LINES, BACK, ROWS>(roots, shared, g, t);
            }
        }
    }
};
template <int M, int N, int LINES, bool ROWS, Step INNER, int R>
struct Stages<M, N, LINES, ROWS, INNER, R> {
    static void run(device const float2* roots, threadgroup float2* shared, thread const Lines& g,
                    int t) {
        stage<R, 1, N, LINES, INNER, ROWS>(roots, shared, g, t);
    }
};

// Group (r, field): the mask rows from r ROW_LINES on of one field.
template <Step INNER>
inline void rows(constant Lit& lit, device const float2* roots, device const int2* spans,
                 device float2* box, threadgroup float2* shared, uint2 group, int t) {
    const int r = int(group.x) * ROW_LINES;
    const Lines g{box + (int(group.y) * COLUMN_N + lit.first + r) * ROW_N,
                  1,
                  ROW_N,
                  min(ROW_LINES, lit.rows - r),
                  spans + r,
                  int2(0),
                  nullptr};
    Stages<ROW_N, ROW_N, ROW_LINES, true, INNER, ROW_RADICES>::run(roots, shared, g, t);
}

[[max_total_threads_per_threadgroup(LIT_THREADS)]] kernel void
rows_forward(constant Lit& lit [[buffer(0)]], device const float2* roots [[buffer(1)]],
             device const int2* spans [[buffer(2)]], device float2* box [[buffer(3)]],
             threadgroup float2* shared [[threadgroup(0)]],
             uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    rows<TURN_OUT>(lit, roots, spans, box, shared, group, int(t));
}

[[max_total_threads_per_threadgroup(LIT_THREADS)]] kernel void
rows_back(constant Lit& lit [[buffer(0)]], device const float2* roots [[buffer(1)]],
          device const int2* spans [[buffer(2)]], device float2* box [[buffer(3)]],
          threadgroup float2* shared [[threadgroup(0)]],
          uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    rows<TURN_IN>(lit, roots, spans, box, shared, group, int(t));
}

// Group (c, field): the columns from c COLUMN_LINES on of one field.
[[max_total_threads_per_threadgroup(LIT_THREADS)]] kernel void
columns(constant Lit& lit [[buffer(0)]], device const float2* roots [[buffer(1)]],
        device const float* weight [[buffer(2)]], device float2* box [[buffer(3)]],
        threadgroup float2* shared [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
        uint t [[thread_index_in_threadgroup]]) {
    const int c = int(group.x) * COLUMN_LINES;
    const Lines g{box + int(group.y) * COLUMN_N * ROW_N + c,
                  ROW_N,
                  1,
                  min(COLUMN_LINES, ROW_N - c),
                  nullptr,
                  int2(lit.first, lit.first + lit.rows),
                  weight + c * COLUMN_N};
    Stages<COLUMN_N, COLUMN_N, COLUMN_LINES, false, MIDDLE, COLUMN_RADICES>::run(roots, shared, g,
                                                                                 int(t));
}
