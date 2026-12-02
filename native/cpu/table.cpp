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
constexpr int N_OUTPUTS = 6;         // weight, rabi, chi, slope, cubic, status
constexpr int N_TANGENT_OUTPUTS = 3; // dchi, dslope, dcubic (n_dir > 0)

// The validated arguments of one ak_table call. Complex outputs as (re, im) pairs.
struct TableArgs {
    int64_t n_velocity;
    const double* theta;  // [V][AK_TERMS]
    const double* weight; // [V]
    Directions dirs;      // dtheta [n_dir][V][AK_TERMS]
    int64_t n_rabi;
    const double* rabi; // [N]
    cd* chi;            // [N]
    cd* dchi;           // [n_dir][N]
    cd* slope;          // [1]
    cd* cubic;          // [1]
    cd* dslope;         // [n_dir]
    cd* dcubic;         // [n_dir]
    int32_t* status;    // [V]
};

// Per-class outputs of the pole setup, owned by one ak_table call (tangent arrays empty when
// n_dir == 0).
struct ClassPoles {
    std::vector<cd> mu, gamma, slope, cubic; // [V][rank_oe], [V]
    std::vector<cd> e, f, dslope, dcubic;    // [n_dir][V][rank_oe], [n_dir][V]

    ClassPoles(int64_t n_velocity, int64_t rank, int32_t n_dir)
        : mu(n_velocity * rank), gamma(n_velocity * rank), slope(n_velocity), cubic(n_velocity),
          e(n_dir * n_velocity * rank), f(n_dir * n_velocity * rank), dslope(n_dir * n_velocity),
          dcubic(n_dir * n_velocity) {}

    PoleOut out(int32_t* status) {
        return PoleOut{mu.data(), gamma.data(), slope.data(),  cubic.data(), status,
                       e.data(),  f.data(),     dslope.data(), dcubic.data()};
    }
};

// LU values of the status-1 classes (N4 step 2) and their tangents (N5): values[v][k] =
// weight_v readout / Omega_k, tangents[d][v][k] = weight_v dreadout / Omega_k. Both empty when no
// class takes the LU path; rows of the other classes stay 0.
struct Fallback {
    std::vector<cd> values;   // [V][N]
    std::vector<cd> tangents; // [n_dir][V][N]
};

std::vector<int64_t> fallback_classes(const int32_t* status, int64_t n_velocity) {
    std::vector<int64_t> classes;
    for (int64_t v = 0; v < n_velocity; ++v) {
        if (status[v] == STATUS_FALLBACK) {
            classes.push_back(v);
        }
    }
    return classes;
}

// rows[i] = src[classes[i / N]] for i < |classes| N; column 2 set to rabi[i % N] when rabi is
// given (values), kept otherwise (tangent directions, validated 0).
void class_rows(const double* src, const std::vector<int64_t>& classes, int64_t n_rabi,
                const double* rabi, double* rows) {
    const int64_t batch = static_cast<int64_t>(classes.size()) * n_rabi;
    for (int64_t i = 0; i < batch; ++i) {
        const double* from = src + classes[i / n_rabi] * THETA_STRIDE;
        double* row = rows + i * THETA_STRIDE;
        std::copy(from, from + THETA_STRIDE, row);
        if (rabi != nullptr) {
            row[RABI_COLUMN] = rabi[i % n_rabi];
        }
    }
}

// out[v][k] = weight_v readout_i / Omega_k for the LU readouts [|classes| N][2].
void store_fallback(const double* readout, const std::vector<int64_t>& classes, const TableArgs& a,
                    cd* out) {
    const int64_t batch = static_cast<int64_t>(classes.size()) * a.n_rabi;
    for (int64_t i = 0; i < batch; ++i) {
        const int64_t v = classes[i / a.n_rabi];
        const int64_t k = i % a.n_rabi;
        const cd r(readout[2 * i], readout[2 * i + 1]);
        out[v * a.n_rabi + k] = a.weight[v] * r / a.rabi[k];
    }
}

// Status-1 classes: theta_v with theta[2] = Omega_k for every node, one LU batch with every
// direction (the N2 tangent path reuses the factors).
Fallback fallback_readouts(const Plan& p, const ak_context& ctx, const TableArgs& a) {
    Fallback out;
    const std::vector<int64_t> classes = fallback_classes(a.status, a.n_velocity);
    if (classes.empty()) {
        return out;
    }
    const int32_t n_dir = a.dirs.n_dir;
    const int64_t batch = static_cast<int64_t>(classes.size()) * a.n_rabi;
    std::vector<double> rows(batch * THETA_STRIDE), drows(n_dir * batch * THETA_STRIDE);
    class_rows(a.theta, classes, a.n_rabi, a.rabi, rows.data());
    for (int32_t d = 0; d < n_dir; ++d) {
        class_rows(a.dirs.dtheta + d * a.n_velocity * THETA_STRIDE, classes, a.n_rabi, nullptr,
                   drows.data() + d * batch * THETA_STRIDE);
    }
    std::vector<double> readout(batch * 2), dreadout(n_dir * batch * 2);
    run_direct_batch(&p, ctx.precision, ctx.n_threads, batch, rows.data(), n_dir,
                     n_dir > 0 ? drows.data() : nullptr, readout.data(),
                     n_dir > 0 ? dreadout.data() : nullptr);
    out.values.assign(a.n_velocity * a.n_rabi, cd(0.0));
    store_fallback(readout.data(), classes, a, out.values.data());
    out.tangents.assign(n_dir * a.n_velocity * a.n_rabi, cd(0.0));
    for (int32_t d = 0; d < n_dir; ++d) {
        store_fallback(dreadout.data() + d * batch * 2, classes, a,
                       out.tangents.data() + d * a.n_velocity * a.n_rabi);
    }
    return out;
}

// out[v][j] = weight_v x[v][j] over V classes of `rank` entries.
std::vector<cd> weighted(const double* weight, const cd* x, int64_t n_velocity, int64_t rank) {
    std::vector<cd> out(n_velocity * rank);
    for (int64_t v = 0; v < n_velocity; ++v) {
        for (int64_t j = 0; j < rank; ++j) {
            out[v * rank + j] = weight[v] * x[v * rank + j];
        }
    }
    return out;
}

// sum_v weight_v x_v by recursive halving (N4).
cd weighted_sum(const double* weight, const cd* x, int64_t n_velocity) {
    const std::vector<cd> wx = weighted(weight, x, n_velocity, 1);
    cd total;
    pairwise_sum<cd, 1>(wx.data(), 0, n_velocity, &total);
    return total;
}

// chi over Omega from the poles, the LU values of status-1 classes and NaN for status 2.
ak_status evaluate_values(const Plan& p, const ak_context& ctx, const TableArgs& a,
                          const ClassPoles& c, const Fallback& fb) {
    const std::vector<cd> wgamma = weighted(a.weight, c.gamma.data(), a.n_velocity, p.rank_oe);
    // fb.values is empty (data() unread) when no class takes the LU path.
    const EvalInput in{.n_velocity = a.n_velocity,
                       .rank = p.rank_oe,
                       .n_rabi = a.n_rabi,
                       .mu = c.mu.data(),
                       .wgamma = wgamma.data(),
                       .status = a.status,
                       .fallback = fb.values.data(),
                       .rabi = a.rabi};
    return evaluate_table(in, ctx.precision, ctx.n_threads, a.chi);
}

// dchi of every direction: sum_v w_v (e d + Omega^2 f d^2), the LU tangents for status 1.
ak_status evaluate_tangents(const Plan& p, const ak_context& ctx, const TableArgs& a,
                            const ClassPoles& c, const Fallback& fb) {
    const int64_t per_dir = a.n_velocity * p.rank_oe;
    for (int32_t d = 0; d < a.dirs.n_dir; ++d) {
        const std::vector<cd> we =
            weighted(a.weight, c.e.data() + d * per_dir, a.n_velocity, p.rank_oe);
        const std::vector<cd> wf =
            weighted(a.weight, c.f.data() + d * per_dir, a.n_velocity, p.rank_oe);
        const cd* fallback =
            fb.tangents.empty() ? nullptr : fb.tangents.data() + d * a.n_velocity * a.n_rabi;
        const EvalInput in{.n_velocity = a.n_velocity,
                           .rank = p.rank_oe,
                           .n_rabi = a.n_rabi,
                           .mu = c.mu.data(),
                           .wgamma = we.data(),
                           .status = a.status,
                           .fallback = fallback,
                           .rabi = a.rabi,
                           .wf = wf.data()};
        const ak_status s = evaluate_table(in, ctx.precision, ctx.n_threads, a.dchi + d * a.n_rabi);
        if (s != AK_OK) {
            return s;
        }
    }
    return AK_OK;
}

// slope = sum_v w_v slope_v, cubic likewise, and their tangents per direction.
void sum_closed_forms(const TableArgs& a, const ClassPoles& c) {
    *a.slope = weighted_sum(a.weight, c.slope.data(), a.n_velocity);
    *a.cubic = weighted_sum(a.weight, c.cubic.data(), a.n_velocity);
    for (int32_t d = 0; d < a.dirs.n_dir; ++d) {
        a.dslope[d] = weighted_sum(a.weight, c.dslope.data() + d * a.n_velocity, a.n_velocity);
        a.dcubic[d] = weighted_sum(a.weight, c.dcubic.data() + d * a.n_velocity, a.n_velocity);
    }
}

// Pole setup (Schur path, or geev and tangents when n_dir > 0), LU fallback, eval over Omega,
// then the weighted slope and cubic.
ak_status run_table(const Plan& p, const ak_lapack& lap, const ak_context& ctx,
                    const TableArgs& a) {
    ClassPoles c(a.n_velocity, p.rank_oe, a.dirs.n_dir);
    const ak_status poles = run_poles(p, lap, ctx, a.n_velocity, a.theta, a.dirs, c.out(a.status));
    if (poles != AK_OK) {
        return poles;
    }
    const Fallback fb = fallback_readouts(p, ctx, a);
    const ak_status values = evaluate_values(p, ctx, a, c, fb);
    if (values != AK_OK) {
        return values;
    }
    const ak_status tangents = evaluate_tangents(p, ctx, a, c, fb);
    if (tangents != AK_OK) {
        return tangents;
    }
    sum_closed_forms(a, c);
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
        const ak_status shapes = check_shapes(n_velocity, n_dir, theta);
        if (shapes != AK_OK) {
            return shapes;
        }
        if (n_rabi < 1) {
            return AK_E_SHAPE;
        }
        const void* const outputs[N_OUTPUTS] = {weight, rabi, chi, slope, cubic, status};
        const ak_status pointers = check_outputs(outputs, N_OUTPUTS);
        if (pointers != AK_OK) {
            return pointers;
        }
        const void* const tangents[N_TANGENT_OUTPUTS] = {dchi, dslope, dcubic};
        const ak_status directions =
            check_directions(n_velocity, n_dir, dtheta, tangents, N_TANGENT_OUTPUTS);
        if (directions != AK_OK) {
            return directions;
        }
        const ak_status rank = check_rank(*found);
        if (rank != AK_OK) {
            return rank;
        }
        const ak_lapack* lapack = lapack_routines();
        if (!lapack_bound(lapack)) {
            return AK_E_LAPACK;
        }
        const TableArgs args{n_velocity,
                             theta,
                             weight,
                             Directions{n_dir, n_velocity, dtheta},
                             n_rabi,
                             rabi,
                             reinterpret_cast<cd*>(chi),
                             reinterpret_cast<cd*>(dchi),
                             reinterpret_cast<cd*>(slope),
                             reinterpret_cast<cd*>(cubic),
                             reinterpret_cast<cd*>(dslope),
                             reinterpret_cast<cd*>(dcubic),
                             status};
        return run_table(*found, *lapack, *ctx, args);
    } catch (...) {
        return AK_E_MEMORY;
    }
}
