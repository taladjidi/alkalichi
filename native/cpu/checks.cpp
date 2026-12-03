#include "checks.h"
#include "isa.h"

namespace {

// Smallest rank_oe the pole kernels take. It came from LAPACK's Schur step, which carried
// W = [q, Re t, Im t] as rows 1..3 of a k x k Z (IHIZ = 3 <= N = k); schur.h carries them as a
// 3 x k block at any k, and the kernels are tested at k = 1 and 2 (tests/test_schur.py). The
// limit is kept for now: a basis of lower rank takes the direct solver (alkalichi/table.py).
constexpr int MIN_RANK = 3;

} // namespace

ak_status check_context(const ak_context* ctx) {
    if (ctx == nullptr) {
        return AK_E_SHAPE;
    }
    if (ctx->memory != AK_HOST) {
        return AK_E_DEVICE;
    }
    if (ctx->precision != AK_F64 && ctx->precision != AK_F32) {
        return AK_E_SHAPE;
    }
    return AK_OK;
}

ak_status check_cond_max(const ak_context& ctx) {
    return ctx.cond_max >= 0.0 ? AK_OK : AK_E_SHAPE; // a NaN fails too
}

ak_status check_shapes(int64_t n_velocity, int32_t n_dir, const double* theta) {
    if (n_velocity < 1 || n_dir < 0 || theta == nullptr) {
        return AK_E_SHAPE;
    }
    if (!aligned(theta)) {
        return AK_E_ALIGN;
    }
    return AK_OK;
}

ak_status check_outputs(const void* const* outputs, int count) {
    for (int i = 0; i < count; ++i) {
        if (outputs[i] == nullptr) {
            return AK_E_SHAPE;
        }
        if (!aligned(outputs[i])) {
            return AK_E_ALIGN;
        }
    }
    return AK_OK;
}

ak_status check_rabi_tangent(int64_t count, int32_t n_dir, const double* dtheta) {
    for (int64_t q = 0; q < static_cast<int64_t>(n_dir) * count; ++q) {
        if (dtheta[q * AK_TERMS + AK_RABI_TERM] != 0.0) {
            return AK_E_SHAPE;
        }
    }
    return AK_OK;
}

ak_status check_directions(int64_t n_velocity, int32_t n_dir, const double* dtheta,
                           const void* const* outputs, int count) {
    if (n_dir == 0) {
        return AK_OK; // no tangents: the tangent pointers are not read
    }
    if (dtheta == nullptr) {
        return AK_E_SHAPE;
    }
    if (!aligned(dtheta)) {
        return AK_E_ALIGN;
    }
    const ak_status pointers = check_outputs(outputs, count);
    if (pointers != AK_OK) {
        return pointers;
    }
    return check_rabi_tangent(n_velocity, n_dir, dtheta);
}

ak_status check_rank(const Plan& p) { return p.rank_oe < MIN_RANK ? AK_E_SHAPE : AK_OK; }

extern "C" AK_EXPORT int32_t ak_cpu_min_rank() { return MIN_RANK; }

// 1 when the AVX2 and FMA kernels run (isa.h), 0 on the baseline: tests assert the path they
// compare.
extern "C" AK_EXPORT int32_t ak_cpu_avx2_selected() {
#if defined(AK_HAVE_AVX2)
    return avx2_selected() ? 1 : 0;
#else
    return 0;
#endif
}

bool lapack_bound(const ak_lapack* lap) {
    return lap != nullptr && lap->dgeev != nullptr && lap->zgetrf != nullptr &&
           lap->zgetrs != nullptr && lap->zgecon != nullptr;
}
