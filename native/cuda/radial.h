#ifndef ALKALICHI_CUDA_RADIAL_H
#define ALKALICHI_CUDA_RADIAL_H

#include <cstdint>
#include <memory>

#include "radial_control.h"
#include "slab.h"

// The radial slab solve on the GPU (radial.cu), the port of native/metal/radial.cpp: a slab whose
// convolution is a HODLR matrix (ak_slab_medium convolution) solves every velocity class at once,
// in lockstep, its GMRES state on the device; the host reads the classes' phases between cycles.
// Each class is then checked in float64 on the device and corrected (radial_control.h).

// What one radial solve did (ak_slab_report and its stage_ms are filled by the caller).
struct RadialResult {
    double residual = 0.0; // the largest class's float64 |b - A delta| / (tau |d|)
    int64_t calls = 0, checks = 0,
            refinements = 0; // device applications, float64 checks, corrections
};

// The radial part of ak_slab_create, after build_tables: the HODLR factors on the device (float64
// and float32, ranks padded to 64), the pixel maps and the cuBLAS handle. Throws
// Failure{AK_E_SHAPE} unless the window covers every mask pixel, the leaf is a multiple of 64, 0 <=
// block <= P and g block <= RADIAL_BLOCK within the first leaf, or as copy_hierarchical.
std::shared_ptr<Radial> make_radial(const CudaSlab& s, const ak_slab_medium& m);
// tau = sum a I G * I / sum a I^2 over the mask (a the medium's weight) of the intensity [Wx][Wy]
// (host or device), float64 on `threads` host threads.
double radial_dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity,
                         int32_t threads);
// Every class of a prepared radial slab in T (float for AK_F32 and AK_MIXED, double for AK_F64):
// warm from `initial` (device [V][g][P], or null for 0), delta = M y into `deviation` (device),
// each class with drive checked in float64 and corrected up to RADIAL_REFINEMENTS times.
// wide_drive: the device drive_table. Marks the clock STAGE_PUMP for the cycles, STAGE_DRAIN for
// the checks, STAGE_SETUP for the rest. Failure{AK_E_SHAPE} for restart above RADIAL_RESTART,
// Failure{AK_E_LAPACK} for a singular coarse block.
template <class T>
RadialResult radial_solve(CudaSlab& s, cudaStream_t stream, StageClock& clock,
                          const ak_slab_problem& p, const double* wide_drive, double tau,
                          const double* initial, double* deviation);

#endif // ALKALICHI_CUDA_RADIAL_H
