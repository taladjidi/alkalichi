#include <cstdint>

#include "alkalichi/backend.h"
#include "isa.h"
#include "lu.h"
#include "plan.h"

namespace {

using RunFn = void (*)(const DirectBatch&);

RunFn select_kernel(ak_precision precision) {
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        return precision == AK_F32 ? ak_avx2::run_f32 : ak_avx2::run_f64;
    }
#endif
    return precision == AK_F32 ? ak_base::run_f32 : ak_base::run_f64;
}

} // namespace

void run_direct_batch(const Plan* plan, ak_precision precision, int32_t n_threads, int64_t batch,
                      const double* theta, int32_t n_dir, const double* dtheta, double* readout,
                      double* dreadout) {
    // A zero or non-finite pivot propagates NaN into the readout; no per-system status (ABI
    // v3).
    const DirectBatch job{plan, n_threads, batch, theta, n_dir, dtheta, readout, dreadout};
    select_kernel(precision)(job);
}
