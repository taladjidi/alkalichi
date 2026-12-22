#ifndef ALKALICHI_CPU_CLASS_STARTS_H
#define ALKALICHI_CPU_CLASS_STARTS_H

#include <algorithm>
#include <cstdint>

#include "host_device.h"

// The start of each class of a plane solve from the classes solved before it. The deviation is
// smooth in the velocity, so E = solution - initial (0 when cold) of the next class is extrapolated
// by Newton's backward differences in the class index. A higher order is taken only where its
// difference at the last class (the error that order made there) is clearly below the best lower
// order's: a noisy or small E, near the solve's tolerance, falls back to a low order by itself.

// Largest order: orders 0, 1, 2, 3 take 315, 229, 181, 162 calls cold and 219, 163, 136, 136 on the
// third slab at -2.5 GHz (19 classes), 1444, 954, 733, 873 on the third slab at -1 GHz (99
// classes): one beam, 128^2, 5 W, 50 % structure, tolerance 1e-5, native, M3 Max, 2026-12-22.
constexpr int32_t START_ORDER = 2;
constexpr int32_t TWO_BEAM_START_ORDER = 1;     // with two beams (start_cap)
constexpr int32_t START_SUMS = START_ORDER + 1; // |nabla^j E|^2, j = 0..START_ORDER

// Order k replaces the best lower order where |nabla^k E|^2 is below this fraction of its square. A
// class with a bad start of its own leaves |nabla E| ~ |E|, so the next one falls back to its own
// `initial`; the calls of a normal slab do not depend on it between 0.25 and 1.
constexpr double START_GAIN = 0.5;

// T: double on the CPU and under AK_F64, float in the CUDA float32 solve.
template <class T> struct ClassStarts {
    T* start;           // [n], the start of the class being solved
    float* differences; // [top][n], nabla^j E of the last solved class, 0 before class 0
    int64_t n;
    int32_t top; // order cap: differences kept
};

// The order cap of a solve. With two beams order 2 saves calls cold but costs more on every marched
// slab, whatever the class count: cold then two marched slabs, 99 classes, 2587, 1060, 1309 calls
// at order 1 against 1648, 1388, 2014 at order 2; one beam on 829 classes, 5188, 2175, 2946 against
// 1628, 1485, 1699 (128^2, 5 W, 50 % structure, tolerance 1e-5, native, M3 Max, 2026-12-22).
inline int32_t start_cap(bool two_beams) { return two_beams ? TWO_BEAM_START_ORDER : START_ORDER; }

// Entry e of the start of order `order` from the class's initial value there.
template <class T>
AK_HOST_DEVICE inline T start_entry(const ClassStarts<T>& c, int64_t e, T initial, int32_t order) {
    T sum = initial;
    for (int32_t j = 0; j < order; ++j) {
        sum += static_cast<T>(c.differences[j * c.n + e]);
    }
    return sum;
}

// Entry e of the differences once the class started at `order` is solved, their squares added to
// sums [START_SUMS]. initial = start - its extrapolation: the solution may have overwritten it.
template <class T>
AK_HOST_DEVICE inline void advance_entry(const ClassStarts<T>& c, int64_t e, double solution,
                                         int32_t order, double* sums) {
    const double error = solution - static_cast<double>(c.start[e]);
    T next = start_entry(c, e, static_cast<T>(error), order);
    for (int32_t j = 0; j < c.top; ++j) {
        float& kept = c.differences[j * c.n + e];
        const T before = static_cast<T>(kept);
        kept = static_cast<float>(next);
        sums[j] += static_cast<double>(next) * next;
        next -= before;
    }
    sums[c.top] += static_cast<double>(next) * next;
}

// The order of the next class's start after `solved` classes, from the last one's sums. nabla^k
// needs k + 1 classes; one class alone predicts the next as itself, taken only in a `cold` solve:
// in a marched one the start of class 0 may be the only bad one, and there is no difference yet to
// tell. A NaN sum leaves order 0, the initial.
inline int32_t next_order(const double* sums, int64_t solved, int32_t top, bool cold) {
    if (solved == 1) {
        return cold && sums[0] > 0.0 ? 1 : 0;
    }
    int32_t best = 0;
    for (int32_t k = 1; k <= std::min<int64_t>(solved - 1, top); ++k) {
        best = sums[k] < START_GAIN * sums[best] ? k : best;
    }
    return best;
}

#endif // ALKALICHI_CPU_CLASS_STARTS_H
