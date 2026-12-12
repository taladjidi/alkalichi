#ifndef ALKALICHI_CPU_RADIAL_CONTROL_H
#define ALKALICHI_CPU_RADIAL_CONTROL_H

#include <cstdint>

// The control of the GPU radial slab solves (native/metal/radial.cpp, native/cuda/radial.cu):
// restarted GMRES of every velocity class in lockstep on the device, stopped short of the
// tolerance, then each class checked in float64 and corrected.

constexpr int32_t RADIAL_RESTART = 32; // longest Krylov cycle (the device state arrays)
constexpr int64_t RADIAL_BLOCK = 2048; // largest coarse block g p: 8 KiB of float group memory
// The device's aim over the tolerance: of the aims tolerance and tolerance - 2.5e-6 at tolerance
// 1e-5 (the latter the float32 margin it replaces), the lower one gave the lower warm median
// slab_solve on the fit's 200-slab marches (2048 nodes, 19 x 10 classes, M3 Max, 2026-12-11):
// 37.4 against 40.2 ms on the fluid alone, 37.6 against 40.1 ms on the pair, the higher one
// sending about half the classes to a correction solve and a second check.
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
