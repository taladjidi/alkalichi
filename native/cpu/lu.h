#ifndef ALKALICHI_CPU_LU_H
#define ALKALICHI_CPU_LU_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "alkalichi/backend.h"
#include "plan.h"
#include "pool.h"

// Target attribute of the kernel templates: lu_avx2.cpp defines it before including this header.
#ifndef LU_TARGET
#define LU_TARGET
#endif

// No-pivot LU over SIMD lanes of systems; port of SCRATCH/ncpu/md/interp.cpp lines 25-37.
constexpr int64_t BLOCKS_PER_CHUNK = 8; // blocks handed to one worker at a time; interp.cpp

// One direct solve: every system shares the plan and the precision of the context.
struct DirectBatch {
    const Plan* plan;
    int32_t n_threads;
    int64_t batch;
    const double* theta; // [batch][AK_TERMS]
    int32_t n_dir;
    const double* dtheta; // [n_dir][batch][AK_TERMS] or nullptr
    double* readout;      // [batch][2]
    double* dreadout;     // [n_dir][batch][2] or nullptr
};

// Entry points per instruction set, each solving the whole batch. Defined in lu_base.cpp
// (baseline ISA) and lu_avx2.cpp (x86_64 only, -mavx2 -mfma).
namespace ak_base {
void run_f64(const DirectBatch& job);
void run_f32(const DirectBatch& job);
} // namespace ak_base

namespace ak_avx2 {
LU_TARGET void run_f64(const DirectBatch& job);
LU_TARGET void run_f32(const DirectBatch& job);
} // namespace ak_avx2

// Solves a validated batch with the kernel of the precision (AVX2 when the CPU has AVX2 and FMA,
// else base). Defined in direct.cpp.
void run_direct_batch(const Plan* plan, ak_precision precision, int32_t n_threads, int64_t batch,
                      const double* theta, int32_t n_dir, const double* dtheta, double* readout,
                      double* dreadout);

namespace {

// SIMD vector of L lanes of T (GCC accepts no dependent vector_size in an alias template).
template <class T, int L> struct vec;
template <> struct vec<double, 2> {
    typedef double type __attribute__((vector_size(2 * sizeof(double))));
};
template <> struct vec<double, 4> {
    typedef double type __attribute__((vector_size(4 * sizeof(double))));
};
template <> struct vec<double, 8> {
    typedef double type __attribute__((vector_size(8 * sizeof(double))));
};
template <> struct vec<float, 4> {
    typedef float type __attribute__((vector_size(4 * sizeof(float))));
};
template <> struct vec<float, 8> {
    typedef float type __attribute__((vector_size(8 * sizeof(float))));
};
template <> struct vec<float, 16> {
    typedef float type __attribute__((vector_size(16 * sizeof(float))));
};
template <class T, int L> using V = typename vec<T, L>::type;

// coef[k][l] = values[s][k] for lane l, system s = min(b0 + l, batch - 1) (tail lanes repeat).
template <class T, int L>
LU_TARGET void load_coefficients(const double* values, int64_t batch, int64_t b0, V<T, L>* coef) {
    for (int l = 0; l < L; ++l) {
        const int64_t s = std::min(b0 + l, batch - 1);
        for (int32_t k = 0; k < AK_TERMS; ++k) {
            coef[k][l] = static_cast<T>(values[s * AK_TERMS + k]);
        }
    }
}

// Packed values of the filled pattern: a[pos] = sum over term entries of coef * value.
template <class T, int L> LU_TARGET void assemble(const Plan& p, const V<T, L>* coef, V<T, L>* a) {
    for (int64_t q = 0; q < p.n_packed; ++q) {
        a[q] = V<T, L>{};
    }
    for (std::size_t e = 0; e < p.entry_pos.size(); ++e) {
        a[p.entry_pos[e]] += coef[p.entry_term[e]] * static_cast<T>(p.entry_value[e]);
    }
}

// In-place elimination: a holds the packed LU factors, iv the reciprocal pivots.
template <class T, int L> LU_TARGET void factor(const Plan& p, V<T, L>* a, V<T, L>* iv) {
    const int32_t* o = p.ops.data();
    for (int64_t k = 0; k < p.n; ++k) {
        const V<T, L> v = static_cast<T>(1) / a[*o++];
        iv[k] = v;
        const int32_t nl = *o++;
        for (int32_t i = 0; i < nl; ++i) {
            V<T, L>& lik = a[*o++];
            lik *= v;
            const V<T, L> l = lik;
            const int32_t nu = *o++;
            for (int32_t j = 0; j < nu; ++j, o += 2) {
                a[o[0]] -= l * a[o[1]];
            }
        }
    }
}

// Solves in place: x holds the right-hand side on entry and the solution on exit.
template <class T, int L>
LU_TARGET void solve(const Plan& p, const V<T, L>* a, const V<T, L>* iv, V<T, L>* x) {
    const int32_t* o = p.fw.data();
    for (int64_t i = 0; i < p.n; ++i) {
        V<T, L> y = x[i];
        const int32_t count = *o++;
        for (int32_t j = 0; j < count; ++j, o += 2) {
            y -= a[o[0]] * x[o[1]];
        }
        x[i] = y;
    }
    o = p.bw.data();
    for (int64_t i = p.n - 1; i >= 0; --i) {
        V<T, L> y = x[i];
        const int32_t count = *o++;
        for (int32_t j = 0; j < count; ++j, o += 2) {
            y -= a[o[0]] * x[o[1]];
        }
        x[i] = y * iv[i];
    }
}

// out = sum over terms of coef[k] * rhs_k in elimination order.
template <class T, int L>
LU_TARGET void combine_rhs(const Plan& p, const V<T, L>* coef, V<T, L>* out) {
    for (int64_t i = 0; i < p.n; ++i) {
        V<T, L> acc{};
        for (int32_t k = 0; k < AK_TERMS; ++k) {
            acc += coef[k] * static_cast<T>(p.rhs_perm[static_cast<std::size_t>(k * p.n + i)]);
        }
        out[i] = acc;
    }
}

// Tangent right-hand side out = db - dA x, from the direction coefficients and the primal x.
template <class T, int L>
LU_TARGET void tangent_rhs(const Plan& p, const V<T, L>* dcoef, const V<T, L>* x, V<T, L>* out) {
    combine_rhs<T, L>(p, dcoef, out);
    for (std::size_t e = 0; e < p.entry_pos.size(); ++e) {
        out[p.entry_row[e]] -=
            dcoef[p.entry_term[e]] * static_cast<T>(p.entry_value[e]) * x[p.entry_col[e]];
    }
}

// out[2 (b0 + l)] = readout . x for each stored lane; out is [batch][2].
template <class T, int L>
LU_TARGET void store_readout(const Plan& p, const V<T, L>* x, int64_t b0, int64_t batch,
                             double* out) {
    V<T, L> re{}, im{};
    for (int64_t i = 0; i < p.n; ++i) {
        re += static_cast<T>(p.readout_perm[static_cast<std::size_t>(2 * i)]) * x[i];
        im += static_cast<T>(p.readout_perm[static_cast<std::size_t>(2 * i + 1)]) * x[i];
    }
    for (int l = 0; l < L && b0 + l < batch; ++l) {
        out[2 * (b0 + l)] = static_cast<double>(re[l]);
        out[2 * (b0 + l) + 1] = static_cast<double>(im[l]);
    }
}

struct FreeDeleter {
    void operator()(void* ptr) const { std::free(ptr); }
};

// One block of L systems starting at b0. work holds packed + 3 n vectors: factors, x, iv, buf.
template <class T, int L>
LU_TARGET void lu_block(const DirectBatch& job, int64_t b0, V<T, L>* work) {
    const Plan& p = *job.plan;
    V<T, L>* a = work;
    V<T, L>* x = a + p.n_packed;
    V<T, L>* iv = x + p.n;
    V<T, L>* buf = iv + p.n;
    V<T, L> coef[AK_TERMS];
    load_coefficients<T, L>(job.theta, job.batch, b0, coef);
    assemble<T, L>(p, coef, a);
    factor<T, L>(p, a, iv);
    combine_rhs<T, L>(p, coef, x);
    solve<T, L>(p, a, iv, x);
    store_readout<T, L>(p, x, b0, job.batch, job.readout);
    for (int32_t d = 0; d < job.n_dir; ++d) {
        V<T, L> dcoef[AK_TERMS];
        load_coefficients<T, L>(job.dtheta + d * job.batch * AK_TERMS, job.batch, b0, dcoef);
        tangent_rhs<T, L>(p, dcoef, x, buf);
        solve<T, L>(p, a, iv, buf);
        store_readout<T, L>(p, buf, b0, job.batch, job.dreadout + d * job.batch * 2);
    }
}

// Every block of the batch, with one scratch vector per worker thread.
template <class T, int L> LU_TARGET void run_blocks(const DirectBatch& job) {
    const int64_t n_blocks = (job.batch + L - 1) / L;
    const auto work_size = static_cast<std::size_t>(job.plan->n_packed + 3 * job.plan->n);
    const int64_t n_chunks = (n_blocks + BLOCKS_PER_CHUNK - 1) / BLOCKS_PER_CHUNK;
    const auto n_workers =
        static_cast<std::size_t>(std::max<int64_t>(1, std::min<int64_t>(job.n_threads, n_chunks)));
    // Not std::vector<V>: GCC drops the vector alignment on template arguments and allocates
    // with plain operator new (16 B), so aligned AVX stores fault.
    const std::size_t bytes = n_workers * work_size * sizeof(V<T, L>);
    std::unique_ptr<V<T, L>, FreeDeleter> work(
        static_cast<V<T, L>*>(std::aligned_alloc(alignof(V<T, L>), bytes)));
    if (work == nullptr) {
        throw std::bad_alloc();
    } else {
        std::memset(work.get(), 0, bytes);
    }
    V<T, L>* base = work.get();
    parallel_for(n_blocks, job.n_threads, BLOCKS_PER_CHUNK, [&](int64_t block, int32_t thread) {
        lu_block<T, L>(job, block * L, base + static_cast<std::size_t>(thread) * work_size);
    });
}

} // namespace

#endif // ALKALICHI_CPU_LU_H
