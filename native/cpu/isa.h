#ifndef ALKALICHI_CPU_ISA_H
#define ALKALICHI_CPU_ISA_H

#include <cstdlib>
#include <cstring>

// Set to BASELINE_ON to run the baseline kernels on a CPU with AVX2 and FMA, and the library's own
// LU in place of Accelerate's on macOS (panel_lu.cpp): tests compare both paths on one machine,
// benchmarks time both. Any other value (0, empty) keeps the faster path.
constexpr const char* BASELINE_ENV = "ALKALICHI_CPU_BASELINE";
constexpr const char* BASELINE_ON = "1";

inline bool baseline_forced() {
    const char* value = std::getenv(BASELINE_ENV);
    return value != nullptr && std::strcmp(value, BASELINE_ON) == 0;
}

#if defined(AK_HAVE_AVX2)
// True when the AVX2 and FMA kernels run: the CPU has both and the baseline is not forced. Read at
// every dispatch (LU in direct.cpp, Omega evaluation in eval.cpp, pumping items in pumping.cpp,
// slab columns in columns.cpp).
inline bool avx2_selected() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && !baseline_forced();
}
#endif

#endif // ALKALICHI_CPU_ISA_H
