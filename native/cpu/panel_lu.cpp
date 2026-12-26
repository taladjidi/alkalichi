// LU with partial pivoting by panels of columns on the calling thread: panel_getrf (panel_lu.h) and
// the dense solve of the C ABI, ak_solve (backend.h).

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "alkalichi/backend.h"
#include "checks.h"
#include "export.h"
#include "isa.h"
#include "lapack.h"
#include "panel_lu.h"
#include "panel_lu_kernel.h"
#include "small.h"

namespace ak_base {

int factor_matrix(int n, double* a, int* piv) { return factor_panels(n, a, piv); }

} // namespace ak_base

int panel_getrf(int n, double* a, int* piv) {
#if defined(__APPLE__)
    const ak_lapack* routines = lapack_routines();
    if (routines != nullptr && !baseline_forced()) {
        int info = 0;
        routines->dgetrf(&n, &n, a, &n, piv, &info);
        for (int k = 0; k < n; ++k) {
            --piv[k]; // dgetrf counts rows from 1
        }
        return info;
    }
#endif
#if defined(AK_HAVE_AVX2)
    if (avx2_selected()) {
        return ak_avx2::factor_matrix(n, a, piv);
    }
#endif
    return ak_base::factor_matrix(n, a, piv);
}

namespace {

ak_status check_solve(int32_t n, int32_t n_rhs, const double* a, const double* b) {
    if (a == nullptr || b == nullptr) {
        return AK_E_ARG;
    } else if (!aligned(a) || !aligned(b)) {
        return AK_E_ALIGN;
    } else if (n < 1 || n_rhs < 1 ||
               int64_t{n} * std::max(n, n_rhs) > std::numeric_limits<int32_t>::max()) {
        return AK_E_SHAPE; // small_getrs indexes with int
    } else {
        return AK_OK;
    }
}

} // namespace

extern "C" AK_EXPORT ak_status ak_solve(int32_t n, int32_t n_rhs, double* a, double* b) {
    const ak_status checked = check_solve(n, n_rhs, a, b);
    if (checked != AK_OK) {
        return checked;
    }
    try {
        // a NaN beside a zero pivot would otherwise read as a singular matrix
        if (!all_finite(a, int64_t{n} * n)) {
            std::fill_n(b, int64_t{n} * n_rhs, std::numeric_limits<double>::quiet_NaN());
            return AK_OK;
        }
        std::vector<int> pivots(static_cast<std::size_t>(n));
        if (panel_getrf(n, a, pivots.data()) != 0) {
            return AK_E_LAPACK;
        }
        small_getrs(n, n_rhs, a, pivots.data(), b);
        return AK_OK;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}
