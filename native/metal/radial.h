#ifndef ALKALICHI_METAL_RADIAL_H
#define ALKALICHI_METAL_RADIAL_H

#include <cstdint>
#include <memory>
#include <vector>

#include "slab.h"

// The radial slab solve on the Apple GPU (radial.cpp, radial.metal): a slab whose convolution is
// a HODLR matrix (ak_slab_medium convolution) solves every velocity class at once, in lockstep,
// one command buffer per GMRES cycle; its setup (tau, drives, warm start, coarse block), its
// float64 check of each class and readout stay on the host.

constexpr int32_t RADIAL_RESTART = 32;    // longest Krylov cycle (radial.metal state arrays)
constexpr int64_t RADIAL_BLOCK = 2048;    // largest coarse block g p: 8 KiB of group memory
constexpr uint32_t RADIAL_THREADS = 1024; // threads of a per-class group, at most
constexpr uint32_t RADIAL_SIMDS = RADIAL_THREADS / 32; // SIMD groups of 32 threads in it

struct Radial; // radial.cpp

// The radial part of ak_slab_create, after build_tables: the HODLR factors (float64 for tau,
// float32 on the device) and the coarse block. Throws Failure(AK_E_SHAPE) unless the window
// covers every mask pixel, the leaf is a multiple of 64 and g block <= RADIAL_BLOCK, or as
// copy_hierarchical; Failure(AK_E_MEMORY).
std::shared_ptr<Radial> make_radial(const MetalSlab& s, const ak_slab_medium& m);
// tau = sum a I G * I / sum a I^2 over the mask (a the medium's weight), float64 on the host.
double radial_dwell_time(const MetalSlab& s, const double* intensity, int32_t threads);
// The start delta0 [V][g][P] of the next radial_solve, to be written by the caller (zeros for a
// cold start); makes the solve's buffers for `restart` (Failure(AK_E_SHAPE) above RADIAL_RESTART).
float* radial_start(MetalSlab& s, int32_t restart);

struct RadialResult {
    // [V] float64 |b - A delta| / (tau |d|), 0 for a class without drive
    std::vector<double> residual;
    int64_t calls = 0, trips = 0;        // float32 device applications, command buffers
    int64_t checks = 0, refinements = 0; // float64 class checks, correction solves
    double gpu_ms = 0.0, block_ms = 0.0, drive_ms = 0.0, check_ms = 0.0;
};

// Every class after prepare (or lookup_nodes and finish_prepare at tau) and radial_start: warm
// from the start unless cold, delta = M y into `deviation` [V][g][P] in the state's T (float or
// double), then each class checked in float64 as stored; a class above p.tolerance gets up to
// AK_METAL_REFINEMENTS correction solves and keeps its residual if still above. table:
// drive_table.
template <typename T>
RadialResult radial_solve(MetalSlab& s, const ak_slab_problem& p, const double* table, double tau,
                          bool warm, int32_t threads, T* deviation);

#endif // ALKALICHI_METAL_RADIAL_H
