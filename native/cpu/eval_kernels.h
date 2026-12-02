#ifndef ALKALICHI_CPU_EVAL_KERNELS_H
#define ALKALICHI_CPU_EVAL_KERNELS_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "alkalichi/backend.h"
#include "eval.h"
#include "pool.h"

// Target attribute of the kernel templates: eval_avx2.cpp defines it before including this header.
#ifndef EVAL_TARGET
#define EVAL_TARGET
#endif

// Entry points per instruction set (the LU pattern of lu.h). Defined in eval.cpp (baseline ISA)
// and eval_avx2.cpp (x86_64 only, avx2 and fma).
namespace ak_base {
ak_status eval_f64(const EvalInput& in, int32_t n_threads, std::complex<double>* chi);
ak_status eval_f32(const EvalInput& in, int32_t n_threads, std::complex<double>* chi);
} // namespace ak_base

namespace ak_avx2 {
EVAL_TARGET ak_status eval_f64(const EvalInput& in, int32_t n_threads, std::complex<double>* chi);
EVAL_TARGET ak_status eval_f32(const EvalInput& in, int32_t n_threads, std::complex<double>* chi);
} // namespace ak_avx2

namespace {

constexpr int LANES_F64 = 8;      // Omega lanes per block, float64 (N4)
constexpr int LANES_F32 = 16;     // Omega lanes per block, float32 (N4)
constexpr size_t SIMD_ALIGN = 64; // bytes; scratch alignment (aligned_alloc, as run_blocks in lu.h)
constexpr int64_t BLOCKS_PER_CHUNK = 1;
// status 2 (singular sector block) is every other value: NaN

template <class T> std::vector<std::complex<T>> converted(const std::complex<double>* x, size_t n) {
    std::vector<std::complex<T>> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::complex<T>(static_cast<T>(x[i].real()), static_cast<T>(x[i].imag()));
    }
    return out;
}

// Sum over the rank poles of one class at the L Omegas of a block: d = conj(den)/|den|^2 with
// den = 1 - Omega^2 mu. gamma carries no 1/Omega: N3 gamma is the residue of c/Omega (test_native).
template <class T, int L>
EVAL_TARGET void pole_class(const std::complex<T>* mu, const std::complex<T>* wgamma, int64_t rank,
                            const T* om2, T* out) {
    T re[L] = {};
    T im[L] = {};
    for (int64_t j = 0; j < rank; ++j) {
        const T mr = mu[j].real();
        const T mi = mu[j].imag();
        const T gr = wgamma[j].real();
        const T gi = wgamma[j].imag();
        for (int l = 0; l < L; ++l) {
            const T dr = T(1) - om2[l] * mr;
            const T di = -om2[l] * mi;
            const T inv = T(1) / (dr * dr + di * di);
            const T cr = dr * inv;
            const T ci = -di * inv;
            re[l] += gr * cr - gi * ci;
            im[l] += gr * ci + gi * cr;
        }
    }
    for (int l = 0; l < L; ++l) {
        out[2 * l] = re[l];
        out[2 * l + 1] = im[l];
    }
}

// Tangent of one class at the L Omegas of a block (N5): sum_j we_j d_j + Omega^2 wf_j d_j^2, with
// d as in pole_class.
template <class T, int L>
EVAL_TARGET void pole_tangent_class(const std::complex<T>* mu, const std::complex<T>* we,
                                    const std::complex<T>* wf, int64_t rank, const T* om2, T* out) {
    T re[L] = {};
    T im[L] = {};
    for (int64_t j = 0; j < rank; ++j) {
        const T mr = mu[j].real();
        const T mi = mu[j].imag();
        const T er = we[j].real();
        const T ei = we[j].imag();
        const T fr = wf[j].real();
        const T fi = wf[j].imag();
        for (int l = 0; l < L; ++l) {
            const T dr = T(1) - om2[l] * mr;
            const T di = -om2[l] * mi;
            const T inv = T(1) / (dr * dr + di * di);
            const T cr = dr * inv;
            const T ci = -di * inv;
            const T sr = om2[l] * (cr * cr - ci * ci); // Omega^2 d^2
            const T si = om2[l] * (T(2) * cr * ci);
            re[l] += er * cr - ei * ci + fr * sr - fi * si;
            im[l] += er * ci + ei * cr + fr * si + fi * sr;
        }
    }
    for (int l = 0; l < L; ++l) {
        out[2 * l] = re[l];
        out[2 * l + 1] = im[l];
    }
}

// Status 1: the LU value at the lane's Omega (tail lanes repeat the last one).
template <class T, int L>
EVAL_TARGET void fallback_class(const EvalInput& in, int64_t v, int64_t k0, int64_t cnt, T* out) {
    for (int l = 0; l < L; ++l) {
        const std::complex<double> x =
            in.fallback[v * in.n_rabi + k0 + std::min<int64_t>(l, cnt - 1)];
        out[2 * l] = static_cast<T>(x.real());
        out[2 * l + 1] = static_cast<T>(x.imag());
    }
}

// Status 2: no value for this class.
template <class T, int L> EVAL_TARGET void nan_class(T* out) {
    for (int i = 0; i < 2 * L; ++i) {
        out[i] = std::numeric_limits<T>::quiet_NaN();
    }
}

// Evaluates the L Omegas of one block starting at k0 (cnt of them are stored). wf == nullptr:
// values, else the tangent pass.
template <class T, int L>
EVAL_TARGET void eval_block(const EvalInput& in, const std::complex<T>* mu,
                            const std::complex<T>* wgamma, const std::complex<T>* wf, int64_t k0,
                            int64_t cnt, T* sums, std::complex<double>* chi) {
    T om2[L];
    for (int l = 0; l < L; ++l) {
        const T om = static_cast<T>(in.rabi[k0 + std::min<int64_t>(l, cnt - 1)]);
        om2[l] = om * om;
    }
    for (int64_t v = 0; v < in.n_velocity; ++v) {
        T* out = sums + v * 2 * L;
        const int32_t status = in.status[v];
        if (status == AK_CLASS_POLES && wf == nullptr) {
            pole_class<T, L>(mu + v * in.rank, wgamma + v * in.rank, in.rank, om2, out);
        } else if (status == AK_CLASS_POLES) {
            pole_tangent_class<T, L>(mu + v * in.rank, wgamma + v * in.rank, wf + v * in.rank,
                                     in.rank, om2, out);
        } else if (status == AK_CLASS_FALLBACK) {
            fallback_class<T, L>(in, v, k0, cnt, out);
        } else {
            nan_class<T, L>(out);
        }
    }
    T total[2 * L];
    pairwise_sum<T, 2 * L>(sums, 0, in.n_velocity, total);
    for (int64_t l = 0; l < cnt; ++l) {
        chi[k0 + l] = std::complex<double>(total[2 * l], total[2 * l + 1]);
    }
}

// One Omega block per call; thread selects its scratch slice (PoleJob pattern).
template <class T, int L> struct EvalJob {
    const EvalInput* in;
    const std::complex<T>* mu;
    const std::complex<T>* wgamma;
    const std::complex<T>* wf; // nullptr: values
    T* base;
    size_t stride; // scratch elements per thread
    std::complex<double>* chi;

    EVAL_TARGET void operator()(int64_t b, int32_t thread) const {
        const int64_t k0 = b * L;
        const int64_t cnt = std::min<int64_t>(L, in->n_rabi - k0);
        eval_block<T, L>(*in, mu, wgamma, wf, k0, cnt, base + thread * stride, chi);
    }
};

template <class T, int L>
EVAL_TARGET ak_status run_eval(const EvalInput& in, int32_t n_threads, std::complex<double>* chi) {
    const size_t n_pole = static_cast<size_t>(in.n_velocity * in.rank);
    const auto mu = converted<T>(in.mu, n_pole);
    const auto wgamma = converted<T>(in.wgamma, n_pole);
    const auto wf = converted<T>(in.wf, in.wf == nullptr ? 0 : n_pole);
    const int32_t threads = std::max<int32_t>(n_threads, 1);
    const size_t sum_bytes = static_cast<size_t>(in.n_velocity) * 2 * L * sizeof(T);
    const size_t per_thread = (sum_bytes + SIMD_ALIGN - 1) / SIMD_ALIGN * SIMD_ALIGN;
    std::unique_ptr<void, void (*)(void*)> scratch(
        std::aligned_alloc(SIMD_ALIGN, per_thread * threads), std::free);
    if (!scratch) {
        return AK_E_MEMORY;
    }
    const int64_t n_blocks = (in.n_rabi + L - 1) / L;
    const EvalJob<T, L> job{&in,
                            mu.data(),
                            wgamma.data(),
                            in.wf == nullptr ? nullptr : wf.data(),
                            static_cast<T*>(scratch.get()),
                            per_thread / sizeof(T),
                            chi};
    parallel_for(n_blocks, n_threads, BLOCKS_PER_CHUNK, job);
    return AK_OK;
}

} // namespace

#endif // ALKALICHI_CPU_EVAL_KERNELS_H
