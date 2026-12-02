#ifndef ALKALICHI_CPU_SLAB_OPERATOR_H
#define ALKALICHI_CPU_SLAB_OPERATOR_H

#include <cstdint>

#include "slab.h"

// The pixel work of the tier-2 plane slab on packed vectors [g][P] of one velocity class: the
// operator A M y, the right-hand side, the dwell time, the warm start and the chi readout.

// One class's tables, column-major g x g blocks: S and M at the nodes, S0 and M0.
struct ClassTables {
    const double* generator; // [n_nodes][g][g]
    const double* inverse;   // [n_nodes][g][g]
    const double* outside;
    const double* inverse_outside;
};

ClassTables class_tables(const Slab& s, int64_t v);

// The readout of chi on the window: per node and class, sum_c readout_c F_c / sum_c trace_c F_c.
struct ChiTables {
    const double* thermal; // [g] p_th
    const double* readout; // [n_nodes][V][g] complex, interleaved (re, im)
    const double* trace;   // [n_nodes][V][g]
};

// out = A M y = M y - m G * [(gamma_c + S) M y] (convolve_box with g components); stores
// x = M y in `stored` unless it is null (then pass 3 recomputes M y).
class OperatorRows : public RowWork {
  public:
    OperatorRows(const Slab& s, ClassTables k, const double* y, double* out, double* stored)
        : s_(s), k_(k), y_(y), out_(out), stored_(stored) {}
    void fill(int64_t x, double* rows) const override;
    void drain(int64_t x, const double* rows) const override;

  private:
    const Slab& s_;
    ClassTables k_;
    const double* y_;
    double* out_;
    double* stored_;
};

// b = m G * [m (S - S0) p_th], (S - S0) on the window only (convolve_box with g components).
class DriveRows : public RowWork {
  public:
    DriveRows(const Slab& s, ClassTables k, const double* thermal, double* b)
        : s_(s), k_(k), thermal_(thermal), b_(b) {}
    void fill(int64_t x, double* rows) const override;
    void drain(int64_t x, const double* rows) const override;

  private:
    const Slab& s_;
    ClassTables k_;
    const double* thermal_;
    double* b_;
};

// Dwell time tau = <I, G * I> / <I, I> with I on the window and the mask, 0 for I = 0 (as
// nonlocal_chi._dwell_time); one convolution of one component. Adds its pass times to stage_ms.
double dwell_time(const Slab& s, const double* intensity, int32_t threads, double* stage_ms);

// y = M^-1 delta of one class: the interpolated M solved by LU per window pixel, (1 - tau S0)
// delta off the window. Needs the slab prepared with tau.
void warm_start(const Slab& s, ClassTables k, double tau, const double* delta, double* y,
                int32_t threads);

// chi [Wx][Wy] complex interleaved of the deviation [V][g][P] (delta = 0 off the mask).
void chi_readout(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
                 int32_t threads);

#endif // ALKALICHI_CPU_SLAB_OPERATOR_H
