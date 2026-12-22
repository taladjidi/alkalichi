// AVX2 and FMA kernels of the slab columns, built on x86_64 only (CMakeLists.txt defines
// AK_HAVE_AVX2).
#if defined(AK_HAVE_AVX2)
#define AK_TARGET __attribute__((target("avx2,fma")))

#include "columns_kernels.h"

const RadixKernels& ak_avx2::column_kernels(int radix) { return kernels_of<Vector4>(radix); }

#endif
