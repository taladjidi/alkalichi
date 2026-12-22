#ifndef ALKALICHI_CPU_PUMPING_H
#define ALKALICHI_CPU_PUMPING_H

#include <complex>
#include <cstdint>

// The per-item stage of the structured elimination (alkalichi/elimination.py, _block_pumping) on
// one reflection block, batched over Doppler classes and nodes: per item the n_o x n_o optical
// Schur complement S_O, its pivoted LU, the k x k K, the generator, the rows and, where a line's
// Omega is exactly 0, the analytic slope of its readout, and the growth rate (largest real part of
// the generator's eigenvalues). The rows of the factors are real: Re of the n_lines + 1 complex
// rows, then Im (n_rows = 2 (n_lines + 1)).
struct PumpingShape {
    int32_t n_o;       // optical coherences of the block
    int32_t k;         // slow coordinates of the block
    int32_t n_lines;   // driven lines
    int64_t n_classes; // Doppler classes
    int64_t n_nodes;   // Rabi nodes
};

// What pumping_nodes computes for an item.
enum class PumpingMode : int32_t {
    Corrected = 0, // the generator (A + BY) K^-1 and its rows
    Plain = 1,     // K = 1: the plain Schur complement A + BY and its rows
    Skip = 2,      // nothing: generator and rows 0, growth -infinity
};

// Doubles per class of the packed factors, in this order, every matrix column-major: d_oo
// (n_o x n_o); n then q, one n_o x n_o per line pair a <= b; g (n_lines x n_o x k); h (n_lines x k
// x n_o); a_bu, vu (k x k); vx (n_lines x k x n_o); zu (n_lines x n_o x k); rows_s (n_rows x k);
// rex (n_lines x n_rows x n_o). The fields of elimination.ClassFactors.
int64_t pumping_factor_size(int32_t n_o, int32_t k, int32_t n_lines);

// Fills generator [n_nodes][n_classes][k][k] and rows [n_nodes][n_classes][n_lines + 1][k]
// (row-major) from factors [n_classes][pumping_factor_size], rows_o (n_rows x n_o, column-major)
// and rabi [n_nodes][n_lines], rad/s, and mode [n_nodes][n_classes] (PumpingMode values, checked by
// the caller), on n_threads threads, classes outermost. Each readout row is per unit Omega of its
// line, or its slope d/dOmega where that Omega is 0. growth [n_nodes][n_classes] is the largest
// real part of the eigenvalues of the item's generator (schur.h), s^-1: +infinity when the
// generator is not finite or the QR iteration does not converge, -infinity on a skipped item. A
// Corrected item whose growth exceeds growth_limit is given as Plain, growth included. Returns -1,
// or the smallest item (class * n_nodes + node) whose S_O or K has an exactly zero pivot (its
// outputs are then left unwritten).
int64_t pumping_nodes(const PumpingShape& shape, const double* factors, const double* rows_o,
                      const double* rabi, const int32_t* mode, double growth_limit,
                      double* generator, std::complex<double>* rows, double* growth,
                      int32_t n_threads);

#endif // ALKALICHI_CPU_PUMPING_H
