#ifndef ALKALICHI_CPU_CHECKS_H
#define ALKALICHI_CPU_CHECKS_H

#include <cstdint>

#include "alkalichi/backend.h"
#include "export.h"
#include "lapack.h"
#include "plan.h"

// Argument checks of the C ABI entry points ak_direct, ak_poles and ak_table: AK_OK or the
// ak_status of the first failure.

constexpr std::uintptr_t ALIGNMENT = 8; // bytes; I/O alignment of the ABI (backend.h)

// p is a multiple of ALIGNMENT (nullptr is). Inline: _alkalichi_cuda calls it without checks.cpp.
inline bool aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % ALIGNMENT == 0; }
// ctx non-NULL and precision AK_F64 or AK_F32 (else AK_E_SHAPE), host memory (else AK_E_DEVICE).
ak_status check_context(const ak_context* ctx);
// cond_max >= 0, 0 meaning the ABI default (else AK_E_SHAPE; a NaN fails too). ak_poles, ak_table.
ak_status check_cond_max(const ak_context& ctx);
ak_status check_shapes(int64_t n_velocity, int32_t n_dir, const double* theta);
ak_status check_outputs(const void* const* outputs, int count);
// AK_E_SHAPE if rank_oe < ak_cpu_min_rank(): the Schur system has no rows [q, Re t, Im t] for
// dormhr and dlahqr. ak_poles, ak_table.
ak_status check_rank(const Plan& p);
// Smallest rank_oe that ak_poles and ak_table accept (MIN_RANK; alkalichi/native.py reads it).
extern "C" AK_EXPORT int32_t ak_cpu_min_rank();
// The Rabi frequency comes from theta[2] or rabi only: dtheta[d][i][2] != 0 is AK_E_SHAPE.
ak_status check_rabi_tangent(int64_t count, int32_t n_dir, const double* dtheta);
// n_dir == 0: OK whatever the tangent pointers. n_dir > 0: dtheta and every output non-NULL and
// aligned, and no Rabi tangent.
ak_status check_directions(int64_t n_velocity, int32_t n_dir, const double* dtheta,
                           const void* const* outputs, int count);
// Every routine of ak_lapack bound by ak_cpu_set_lapack.
bool lapack_bound(const ak_lapack* lap);

#endif // ALKALICHI_CPU_CHECKS_H
