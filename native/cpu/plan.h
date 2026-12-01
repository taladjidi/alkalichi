#ifndef ALKALICHI_CPU_PLAN_H
#define ALKALICHI_CPU_PLAN_H

#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"
#include "export.h"

// State of one reduced system. Dense blocks (N1): A_p blocks and P, Q factors are column-major
// (P [n_even][rank_eo], Q [rank_eo][n_odd], ...); the ABI order of P and Q is row-major and is
// converted when the plan is filled.
// Schedule (N2): the system permuted by ak_system.order, in the no-pivot LU op list of
// SCRATCH/ncpu/md/sched.py. Positions index the filled pattern, row-major.
struct Plan {
    int64_t n_even = 0, n_odd = 0, rank_eo = 0, rank_oe = 0;
    std::vector<double> dense_ee[AK_TERMS]; // A_p[even][even]; p != AK_RABI_TERM
    std::vector<double> dense_oo[AK_TERMS]; // A_p[odd][odd]; p != AK_RABI_TERM
    std::vector<double> rhs_even[AK_TERMS]; // rhs_p[even]
    std::vector<double> readout_odd;        // [n_odd][2]
    std::vector<double> p_e, q_e, p_o, q_o;

    int64_t n = 0, n_packed = 0;    // states; positions of the filled pattern
    std::vector<int32_t> ops;       // per pivot k: [diag, nl, (lpos, nu, (dst, upos) x nu) x nl]
    std::vector<int32_t> fw, bw;    // [count, (pos, col) x count] per row, forward and backward
    std::vector<int32_t> entry_pos; // term entries, term-major then row-major then col ascending
    std::vector<int32_t> entry_term, entry_row, entry_col;
    std::vector<double> entry_value;
    std::vector<double> rhs_perm;     // [AK_TERMS][n]
    std::vector<double> readout_perm; // [n][2]
    int64_t flops = 0;                // factor + 2 x packed (R4/sym/reduce.py lines 45-52)
};

// The plan with this id, or nullptr if unknown. The pointer is valid until ak_plan_destroy.
const Plan* find_plan(ak_plan id);

extern "C" AK_EXPORT int64_t ak_cpu_plan_flops(ak_plan plan);

// rank_oe of the plan (columns of the ak_poles gamma output), or -1 if unknown.
extern "C" AK_EXPORT int64_t ak_cpu_plan_rank_oe(ak_plan plan);

#endif // ALKALICHI_CPU_PLAN_H
