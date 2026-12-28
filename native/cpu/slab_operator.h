#ifndef ALKALICHI_CPU_SLAB_OPERATOR_H
#define ALKALICHI_CPU_SLAB_OPERATOR_H

#include <cstdint>
#include <vector>

#include "slab.h"

// The pixel work of the tier-2 plane slab on packed vectors [g][P] of one velocity class: the
// operator A M y, its residual b - A M y, its preconditioner M y, the dwell time, the warm start
// and the chi readout. A `stride` is the doubles between a vector's g components: P for the ABI's
// vectors (ak_slab_apply's y and out, delta, the initial state), ak_slab_solve's padded stride for
// its own (slab_solve.cpp), whose entries past P the pixel work neither reads nor writes.

ClassTables class_tables(const Slab& s, int64_t v);

// out = A M y = M y - m G * [(gamma_c + S) M y] (convolve_box with g components), y and out of
// one stride; pass 1 stores M y in out and pass 3 subtracts the convolution from it in place (out
// == y or disjoint: each pixel's y is read before its M y is stored). Y is double (ak_slab_apply)
// or float (a vector of ak_slab_solve's float32 Krylov basis, widened as it is read); out is
// double.
template <class Y> class OperatorRows : public RowWork {
  public:
    OperatorRows(const Slab& s, ClassTables k, const Y* y, double* out, int64_t stride)
        : s_(s), k_(k), y_(y), out_(out), stride_(stride) {}
    void fill(int64_t x, double* rows) const override;
    void drain(int64_t x, const double* rows) const override;

  private:
    const Slab& s_;
    ClassTables k_;
    const Y* y_;
    double* out_;
    int64_t stride_;
};

// r = b - A M y = m G * [m (S - S0) p_th + (gamma_c + S) M y] - M y in one convolution
// (convolve_box with g components): the right-hand side b = m G * [m (S - S0) p_th] is never
// formed. y null is y = 0 (then r = b). y and out have `stride`; stores x = M y in `stored`
// ([g][P]), always written; per box row x, sums[2 x] = |r|^2 over the row's mask segment and
// sums[2 x + 1] = |m (S - S0) p_th|^2 over its window part.
class ResidualRows : public RowWork {
  public:
    ResidualRows(const Slab& s, ClassTables k, const double* table, const double* y, double* out,
                 int64_t stride, double* stored, double* sums)
        : s_(s), k_(k), table_(table), y_(y), out_(out), stride_(stride), stored_(stored),
          sums_(sums) {}
    void fill(int64_t x, double* rows) const override;
    void drain(int64_t x, const double* rows) const override;

  private:
    const Slab& s_;
    ClassTables k_;
    const double* table_; // the class's [n_nodes][n_defect][g] D_k (slab_tables.h drive_table)
    const double* y_;
    double* out_;
    int64_t stride_;
    double* stored_;
    double* sums_;
};

// Dwell time tau = <I, G * I> / <I, I> with I on the window and the mask, 0 for I = 0 (as
// slab._dwell_time); one convolution of one component. Adds its pass times to stage_ms.
double dwell_time(const Slab& s, const double* intensity, int32_t threads, double* stage_ms);
// The drive strength |(S - S0) p_th| per window pixel [Wx][Wy], over the classes and ground states:
// the map whose dwell time a slab of two intensity axes takes (slab._two_beam_slab_data).
// Needs lookup_nodes; table = drive_table.
std::vector<double> drive_strength(const Slab& s, const double* table, int32_t threads);

// delta ([g][P]) = M y (y of `stride`) of one class: the interpolated M per window pixel, M0 off
// the window (the x = M y that OperatorRows stores, without the pump and the convolution). Needs
// the slab prepared.
void apply_preconditioner(const Slab& s, ClassTables k, const double* y, int64_t stride,
                          double* delta, int32_t threads);

// y (of `stride`) = M^-1 delta ([g][P]) of one class: the interpolated M solved by LU per window
// pixel, (1 - tau S0) delta off the window. Needs the slab prepared with tau.
void warm_start(const Slab& s, ClassTables k, double tau, const double* delta, double* y,
                int64_t stride, int32_t threads);

// E = Z^T A M Z of one class, Z the unit vectors of the coarse block's g p entries (Slab block,
// p pixels): column-major z x z, z = g p, entry (c, q) at c p + q. Exact to rounding without an
// operator call: A M e_(c,q) is M e_c at pixel q minus G's column q times (gamma_c + S) M e_c, and
// the block lies in G's first diagonal block. Needs the slab prepared.
void block_matrix(const Slab& s, ClassTables k, int32_t threads, double* e);

// chi [Wx][Wy] complex interleaved of the deviation [V][g][P] (delta = 0 off the mask), from one
// readout table.
void chi_readout(const Slab& s, const ChiTables& tables, const double* deviation, double* chi,
                 int32_t threads);

// chi [n][Wx][Wy] of a slab of listed nodes from n <= READOUTS_PER_PASS readouts in one pass over
// the pixels, side by side in tables.readout (slab_tables.h side_by_side).
void listed_chi_readout(const Slab& s, const ChiTables& tables, int64_t n, const double* deviation,
                        double* chi, int32_t threads);

#endif // ALKALICHI_CPU_SLAB_OPERATOR_H
