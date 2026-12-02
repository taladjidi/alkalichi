#include "eval_kernels.h"
#include "isa.h"

namespace ak_base {

ak_status eval_f64(const EvalInput& in, int32_t n_threads, std::complex<double>* chi) {
    return run_eval<double, LANES_F64>(in, n_threads, chi);
}

ak_status eval_f32(const EvalInput& in, int32_t n_threads, std::complex<double>* chi) {
    return run_eval<float, LANES_F32>(in, n_threads, chi);
}

} // namespace ak_base

ak_status evaluate_table(const EvalInput& in, ak_precision precision, int32_t n_threads,
                         std::complex<double>* chi) {
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        return precision == AK_F32 ? ak_avx2::eval_f32(in, n_threads, chi)
                                   : ak_avx2::eval_f64(in, n_threads, chi);
    }
#endif
    return precision == AK_F32 ? ak_base::eval_f32(in, n_threads, chi)
                               : ak_base::eval_f64(in, n_threads, chi);
}
