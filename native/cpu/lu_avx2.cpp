// AVX2 and FMA kernels, built on x86_64 only (CMakeLists.txt defines AK_HAVE_AVX2).
#if defined(AK_HAVE_AVX2)
#define LU_TARGET __attribute__((target("avx2,fma")))
#endif

#include "lu.h"

#if defined(AK_HAVE_AVX2)

namespace {

constexpr int F64_LANES = 4; // 256-bit AVX2 registers of doubles
constexpr int F32_LANES = 8; // 256-bit AVX2 registers of floats

} // namespace

namespace ak_avx2 {

LU_TARGET void run_f64(const DirectBatch& job) { run_blocks<double, F64_LANES>(job); }

LU_TARGET void run_f32(const DirectBatch& job) { run_blocks<float, F32_LANES>(job); }

} // namespace ak_avx2

#endif
