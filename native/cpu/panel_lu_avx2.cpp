// AVX2 and FMA LU by panels (panel_lu_kernel.h), built on x86_64 only (CMakeLists.txt defines
// AK_HAVE_AVX2).
#if defined(AK_HAVE_AVX2)
#define PANEL_TARGET __attribute__((target("avx2,fma")))
#endif

#include "panel_lu_kernel.h"

#if defined(AK_HAVE_AVX2)

namespace ak_avx2 {

PANEL_TARGET int factor_matrix(int n, double* a, int* piv) { return factor_panels(n, a, piv); }

} // namespace ak_avx2

#endif
