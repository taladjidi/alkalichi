#include <algorithm>
#include <complex>
#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"
#include "eval.h"
#include "export.h"
#include "lapack.h"
#include "lu.h"
#include "plan.h"
#include "poles.h"

namespace {

constexpr int RABI_COLUMN = AK_RABI_TERM; // theta[2] = Omega in the LU path (N2)
constexpr int THETA_STRIDE = AK_TERMS;
constexpr int N_OUTPUTS = 6; // weight, rabi, chi, slope, cubic, status

// Status-1 classes: theta_v with theta[2] = Omega_k for every node, one LU batch.
// fallback[v][k] = weight_v * readout / Omega_k (N4 step 2). Status-2 and status-0 rows stay 0.
ak_status fallback_readouts(const Plan& p, const ak_context& ctx, int64_t n_velocity,
                            const double* theta, const double* weight, const int32_t* status,
                            int64_t n_rabi, const double* rabi, std::complex<double>* fallback) {
    std::vector<int64_t> classes;
    for (int64_t v = 0; v < n_velocity; ++v) {
        if (status[v] == STATUS_FALLBACK) {
            classes.push_back(v);
        }
    }
    if (classes.empty()) {
        return AK_OK;
    }
    const int64_t batch = static_cast<int64_t>(classes.size()) * n_rabi;
    std::vector<double> rows(batch * THETA_STRIDE);
    for (int64_t i = 0; i < batch; ++i) {
        const int64_t v = classes[i / n_rabi];
        const int64_t k = i % n_rabi;
        double* row = &rows[i * THETA_STRIDE];
        for (int c = 0; c < THETA_STRIDE; ++c) {
            row[c] = theta[v * THETA_STRIDE + c];
        }
        row[RABI_COLUMN] = rabi[k];
    }
    std::vector<double> readout(batch * 2);
    run_direct_batch(&p, ctx.precision, ctx.n_threads, batch, rows.data(), 0, nullptr,
                     readout.data(), nullptr);
    for (int64_t i = 0; i < batch; ++i) {
        const int64_t v = classes[i / n_rabi];
        const int64_t k = i % n_rabi;
        const std::complex<double> r(readout[2 * i], readout[2 * i + 1]);
        fallback[v * n_rabi + k] = weight[v] * r / rabi[k];
    }
    return AK_OK;
}

// N3 setup, LU fallback, eval over Omega, then the weighted slope and cubic.
ak_status run_table(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const double* weight, int64_t n_rabi, const double* rabi,
                    std::complex<double>* chi, std::complex<double>* slope,
                    std::complex<double>* cubic, int32_t* status) {
    const size_t n_pole = static_cast<size_t>(n_velocity * p.rank_oe);
    std::vector<std::complex<double>> mu(n_pole), gamma(n_pole);
    std::vector<std::complex<double>> pole_slope(n_velocity), pole_cubic(n_velocity);
    const PoleOut out{mu.data(), gamma.data(), pole_slope.data(), pole_cubic.data(), status};
    const ak_status poles = run_poles(p, lap, ctx, n_velocity, theta, out);
    if (poles != AK_OK) {
        return poles;
    }
    std::vector<std::complex<double>> wgamma(n_pole);
    for (int64_t v = 0; v < n_velocity; ++v) {
        for (int64_t j = 0; j < p.rank_oe; ++j) {
            wgamma[v * p.rank_oe + j] = weight[v] * gamma[v * p.rank_oe + j];
        }
    }
    // Allocated and zeroed only when a class takes the LU path; empty (data() unread) otherwise.
    const bool has_fallback = std::count(status, status + n_velocity, STATUS_FALLBACK) > 0;
    std::vector<std::complex<double>> fallback(has_fallback ? n_velocity * n_rabi : 0);
    const ak_status lu =
        fallback_readouts(p, ctx, n_velocity, theta, weight, status, n_rabi, rabi, fallback.data());
    if (lu != AK_OK) {
        return lu;
    }
    const EvalInput in{.n_velocity = n_velocity,
                       .rank = p.rank_oe,
                       .n_rabi = n_rabi,
                       .mu = mu.data(),
                       .wgamma = wgamma.data(),
                       .status = status,
                       .fallback = fallback.data(),
                       .rabi = rabi};
    const ak_status eval = evaluate_table(in, ctx.precision, ctx.n_threads, chi);
    if (eval != AK_OK) {
        return eval;
    }
    std::vector<std::complex<double>> w_slope(n_velocity), w_cubic(n_velocity);
    for (int64_t v = 0; v < n_velocity; ++v) {
        w_slope[v] = weight[v] * pole_slope[v];
        w_cubic[v] = weight[v] * pole_cubic[v];
    }
    pairwise_sum<std::complex<double>, 1>(w_slope.data(), 0, n_velocity, slope);
    pairwise_sum<std::complex<double>, 1>(w_cubic.data(), 0, n_velocity, cubic);
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_table(ak_plan plan, const ak_context* ctx, int64_t n_velocity,
                                        const double* theta, const double* weight, int32_t n_dir,
                                        const double* dtheta, int64_t n_rabi, const double* rabi,
                                        double* chi, double* dchi, double* slope, double* cubic,
                                        double* dslope, double* dcubic, int32_t* status) {
    try {
        const Plan* found = find_plan(plan);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        if (ctx->precision != AK_F64 && ctx->precision != AK_F32) {
            return AK_E_SHAPE;
        }
        if (!(ctx->cond_max >= 0.0)) { // 0 = ABI default; a NaN fails too
            return AK_E_SHAPE;
        }
        // Tangents (N5) are not implemented: n_dir > 0 or any tangent pointer is a shape error.
        const ak_status shapes = check_shapes(n_velocity, n_dir, theta);
        if (shapes != AK_OK) {
            return shapes;
        }
        if (n_rabi < 1 || dtheta != nullptr || dchi != nullptr || dslope != nullptr ||
            dcubic != nullptr) {
            return AK_E_SHAPE;
        }
        const void* const outputs[N_OUTPUTS] = {weight, rabi, chi, slope, cubic, status};
        const ak_status pointers = check_outputs(outputs, N_OUTPUTS);
        if (pointers != AK_OK) {
            return pointers;
        }
        const ak_status rank = check_rank(*found);
        if (rank != AK_OK) {
            return rank;
        }
        const ak_lapack* lapack = lapack_routines();
        if (!lapack_bound(lapack)) {
            return AK_E_LAPACK;
        }
        return run_table(*found, *lapack, *ctx, n_velocity, theta, weight, n_rabi, rabi,
                         reinterpret_cast<std::complex<double>*>(chi),
                         reinterpret_cast<std::complex<double>*>(slope),
                         reinterpret_cast<std::complex<double>*>(cubic), status);
    } catch (...) {
        return AK_E_MEMORY;
    }
}
