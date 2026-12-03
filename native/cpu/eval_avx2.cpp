// AVX2 and FMA Omega evaluation, built on x86_64 only (CMakeLists.txt defines AK_HAVE_AVX2). Same
// lanes as the baseline: LANES_F64 = 8 and LANES_F32 = 16 (eval_kernels.h); the timings that chose
// them are not in the repository.
#if defined(AK_HAVE_AVX2)
#define EVAL_TARGET __attribute__((target("avx2,fma")))
#endif

#include "eval_kernels.h"

#if defined(AK_HAVE_AVX2)

namespace ak_avx2 {

EVAL_TARGET ak_status eval_f64(const EvalInput& in, int32_t n_threads, std::complex<double>* chi) {
    return run_eval<double, LANES_F64>(in, n_threads, chi);
}

EVAL_TARGET ak_status eval_f32(const EvalInput& in, int32_t n_threads, std::complex<double>* chi) {
    return run_eval<float, LANES_F32>(in, n_threads, chi);
}

} // namespace ak_avx2

#endif
