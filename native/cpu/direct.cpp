#include <cstdint>

#include "alkalichi/backend.h"
#include "export.h"
#include "lu.h"
#include "plan.h"

namespace {

constexpr uintptr_t ALIGNMENT = 8; // bytes; I/O alignment of the ABI (backend.h)

using RunFn = void (*)(const DirectBatch&);

bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % ALIGNMENT == 0; }

ak_status check_pointers(int64_t batch, const double* theta, int32_t n_dir, const double* dtheta,
                         const double* readout, const double* dreadout) {
    if (batch < 1 || n_dir < 0 || theta == nullptr || readout == nullptr) {
        return AK_E_SHAPE;
    }
    if (n_dir > 0 && (dtheta == nullptr || dreadout == nullptr)) {
        return AK_E_SHAPE;
    }
    if (!aligned(theta) || !aligned(readout) || !aligned(dtheta) || !aligned(dreadout)) {
        return AK_E_ALIGN;
    }
    return AK_OK;
}

// The Rabi frequency comes from theta[2] only: a tangent in Omega is rejected.
ak_status check_rabi_tangent(int64_t batch, int32_t n_dir, const double* dtheta) {
    for (int64_t q = 0; q < static_cast<int64_t>(n_dir) * batch; ++q) {
        if (dtheta[q * AK_TERMS + AK_RABI_TERM] != 0.0) {
            return AK_E_SHAPE;
        }
    }
    return AK_OK;
}

RunFn select_kernel(ak_precision precision) {
#if defined(AK_HAVE_AVX2)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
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
    // v2).
    const DirectBatch job{plan, n_threads, batch, theta, n_dir, dtheta, readout, dreadout};
    select_kernel(precision)(job);
}

extern "C" AK_EXPORT ak_status ak_direct(ak_plan plan, const ak_context* ctx, int64_t batch,
                                         const double* theta, int32_t n_dir, const double* dtheta,
                                         double* readout, double* dreadout) {
    try {
        const Plan* found = find_plan(plan);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        if (ctx == nullptr) {
            return AK_E_SHAPE;
        }
        if (ctx->memory != AK_HOST) {
            return AK_E_DEVICE;
        }
        const ak_status status = check_pointers(batch, theta, n_dir, dtheta, readout, dreadout);
        if (status != AK_OK) {
            return status;
        }
        const ak_status rabi = check_rabi_tangent(batch, n_dir, dtheta);
        if (rabi != AK_OK) {
            return rabi;
        }
        if (ctx->precision != AK_F64 && ctx->precision != AK_F32) {
            return AK_E_SHAPE;
        }
        run_direct_batch(found, ctx->precision, ctx->n_threads, batch, theta, n_dir, dtheta,
                         readout, dreadout);
        return AK_OK;
    } catch (...) {
        return AK_E_MEMORY;
    }
}
