#ifndef ALKALICHI_CPU_RADIAL_CONTROL_H
#define ALKALICHI_CPU_RADIAL_CONTROL_H

#include <cstdint>

// The control of the GPU radial slab solves (native/metal/radial.cpp, native/cuda/radial.cu):
// restarted GMRES of every velocity class in lockstep on the device, stopped short of the
// tolerance, then each class checked in float64 and corrected.

constexpr int32_t RADIAL_RESTART = 32; // longest Krylov cycle (the device state arrays)
constexpr int64_t RADIAL_BLOCK = 2048; // largest coarse block g p: 8 KiB of float group memory
// The GEMM block's tile of C (rows, columns of the field's matrix); the device copies in
// native/cuda/radial.cu and native/metal/radial.metal must match.
constexpr int64_t GEMM_ROWS = 64, GEMM_COLUMNS = 32;
// The class phases of the device state, the first and the last (the device copies in
// native/cuda/radial.cu and native/metal/radial.metal must match).
constexpr int32_t PHASE_RESIDUAL = 0, PHASE_DONE = 3;
// The device's aim is this fraction of the tolerance; measured against tolerance - 2.5e-6 (the
// float32 margin of 2026-12-11), 37.4 against 40.2 ms on the fluid alone
// (benchmarks/profiles/2026-12-11-radial-native.md).
constexpr double RADIAL_AIM_FRACTION = 0.75;
// A cycle that keeps more than this of its first residual has stalled at the float32 floor and
// ends the class, for the float64 check and its correction solves: on the fluid-alone march
// above, cycles keeping 0.995 or more all ended within 1.06 times the aim, slower ones (0.9 to
// 0.99) up to 4 times above it, where a stall of 0.9 ended classes that corrections could not
// bring under the tolerance. 37.4 against 41.8 ms without a stall exit there.
// shortcut: the ratio alone cannot tell the float32 floor from a class that truly converges
// slower than this, which then gets a cycle or two per pass, not max_restarts, and may raise
// "not certified"; measured on five 200-slab marches only (the benchmarks/profiles record
// 2026-12-11-radial-native.md). If a row raises, exit on a stall only at or under the tolerance.
constexpr double RADIAL_STALL_RATIO = 0.995;
// Correction solves of a class whose float64 residual misses the tolerance, at most (metal.h
// AK_METAL_REFINEMENTS, equal to it; the CUDA plane solve's MAX_CORRECTIONS).
constexpr int32_t RADIAL_REFINEMENTS = 3;

#endif // ALKALICHI_CPU_RADIAL_CONTROL_H
