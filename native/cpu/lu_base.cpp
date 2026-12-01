#include "lu.h"

namespace {

// Systems per SIMD block. arm64 (NEON) measured fastest at 4 f64 and 16 f32 lanes
// (R4/lu/times_quiet.txt); the x86_64 baseline (SSE2) takes 2 f64 and 4 f32 lanes.
#if defined(__aarch64__)
constexpr int F64_LANES = 4;
constexpr int F32_LANES = 16;
#else
constexpr int F64_LANES = 2;
constexpr int F32_LANES = 4;
#endif

} // namespace

namespace ak_base {

void run_f64(const DirectBatch& job) { run_blocks<double, F64_LANES>(job); }

void run_f32(const DirectBatch& job) { run_blocks<float, F32_LANES>(job); }

} // namespace ak_base
