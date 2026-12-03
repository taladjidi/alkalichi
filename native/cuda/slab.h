#ifndef ALKALICHI_CUDA_SLAB_H
#define ALKALICHI_CUDA_SLAB_H

#include <cstdint>
#include <memory>
#include <mutex>

#include "alkalichi/backend.h"
#include "device.h"
#include "slab_tables.h"
#include "sweeps.h"

// State of one tier-2 plane slab on the GPU (ak_slab_* of alkalichi/cuda.h): the shared host
// tables (native/cpu/slab_tables.h), their device copies, the complex box and its cuFFT plan.
// The box holds ceil(g / 2) complex fields, components 2f and 2f + 1 of a packed vector in the
// real and imaginary parts of field f: the multiplier is real and even, so one complex transform
// convolves two real components.

constexpr int64_t PARTS = 2; // doubles of a complex value (re, im): the components of a box field
// stage_ms of ak_slab_apply: the operator's passes, in order (backend.h AK_SLAB_STAGES).
constexpr int STAGE_PUMP = 0, STAGE_CONVOLVE = 1, STAGE_DRAIN = 2;
constexpr int STAGE_SETUP =
    AK_SLAB_STAGES + 1; // ak_slab_report.stage_ms: after the sweeps (backend.h)
static_assert(STAGE_DRAIN + 1 == AK_SLAB_STAGES, "stage_ms layout of ak_slab_apply");
// Slots of a true residual's block sums (Sweeps.partial): |r|^2, then |drive|^2.
constexpr int64_t RESIDUAL_NORM = 0, RESIDUAL_DRIVE = 1, RESIDUAL_SUMS = 2;

// What every pixel kernel reads, by value.
struct Geometry {
    int64_t box_y = 0, plane = 0; // plane = Bx By
    int64_t window_x = 0, window_y = 0, offset_x = 0, offset_y = 0;
    int64_t pixels = 0, n_ground = 0, n_velocity = 0, fields = 0;
    double rate = 0.0;
    const int32_t* packed_of = nullptr;  // [Bx][By] packed index of a box pixel, -1 off the mask
    const int32_t* node_index = nullptr; // [Wx][Wy]
    const double* node_weight = nullptr; // [Wx][Wy]
};

// Device copies of the SlabTables arrays of the same names, and the window's interpolation.
struct DeviceTables {
    Device<double> generator, outside, nodes, inverse, inverse_outside;
    Device<int32_t> node_index; // [Wx][Wy] set by prepare (lookup_nodes)
    Device<double> node_weight; // [Wx][Wy]
};

// A cuFFT plan, destroyed with its owner.
struct FftPlan {
    cufftHandle handle = 0;
    bool made = false;
    FftPlan() = default;
    FftPlan(const FftPlan&) = delete;
    FftPlan& operator=(const FftPlan&) = delete;
    ~FftPlan();
};

struct CudaSlab : SlabTables {
    int64_t fields = 0;
    Device<int32_t> packed_of;
    Device<double> spectrum_weight; // [Bx][By] the multiplier on the full grid, times 1 / (Bx By)
    Device<double2> box;            // [fields][Bx][By]
    DeviceTables device;
    FftPlan plan;    // in place, batch `fields`
    std::mutex busy; // serialises prepare, apply and solve on this slab
};

// Shared by slab.cu and solve.cu; defined in slab.cu.
std::shared_ptr<CudaSlab> find_slab(ak_slab id);
// ctx non-null (else AK_E_ARG), precision AK_F64 (else AK_E_SHAPE), memory AK_DEVICE (else
// AK_E_DEVICE).
ak_status check_device_context(const ak_context* ctx);
// The window's interpolation from the intensity [Wx][Wy] (device) on the GPU, the node inverses
// (invert_tables) on min(ctx.n_threads, the pool's) host threads meanwhile, then their device
// copies; prepared is false until all are complete.
void prepare(CudaSlab& s, const ak_context& ctx, double tau, const double* intensity);

// The pixel kernels' launchers (pixels.cu), on `stream`, asynchronous.
Geometry geometry(const CudaSlab& s);
// node_index and node_weight of every window pixel from the intensity [Wx][Wy] (device), as
// native/cpu/slab_pixel.h node_lookup.
void lookup_nodes(const CudaSlab& s, cudaStream_t stream, const double* intensity);
// Class v's tables on the device.
ClassTables device_class(const CudaSlab& s, int64_t v);
// out = A M (scale y); stores x = M (scale y) in `stored` (not null). Marks the three passes on
// `clock` as stages 0, 1, 2 (AK_SLAB_STAGES).
void apply_operator(const CudaSlab& s, cudaStream_t stream, StageClock& clock, int64_t v,
                    const double* y, double scale, double* stored, double* out);
// delta = M y of class v: the x = M y the pump pass stores, without the pump and the convolution
// (as native/cpu/slab_operator.h apply_preconditioner).
void apply_preconditioner(const CudaSlab& s, cudaStream_t stream, int64_t v, const double* y,
                          double* delta);
// |r| and the drive's |m (S - S0) p_th| of one true residual.
struct Residual {
    double norm;
    double drive;
};
// r = b - A M y of class v in one convolution, b = m G * [m (S - S0) p_th] never formed (as
// native/cpu/slab_operator.h ResidualRows): the drive plus the pump of x = M y (stored), r = conv -
// x. y null is y = 0: r = b, stored untouched, timed on `clock` as STAGE_SETUP; else as the
// operator's three passes. thermal [g] on the device; the block sums go
// through sw (rows >= blocks of the box); waits for them.
Residual true_residual(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Sweeps& sw,
                       int64_t v, const double* thermal, const double* y, double* stored,
                       double* r);
// Dwell time tau = <I, G * I> / <I, I> with I [Wx][Wy] (device) on the window and the mask, 0 for
// I = 0 (as native/cpu/slab_operator.h dwell_time); waits for it.
double dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity);
// y = M^-1 delta of class v (as native/cpu/slab_operator.h warm_start).
void warm_start(const CudaSlab& s, cudaStream_t stream, int64_t v, double tau, const double* delta,
                double* y);
// chi [Wx][Wy] complex interleaved of the deviation [V][g][P]; tables on the device.
void chi_readout(const CudaSlab& s, cudaStream_t stream, const ChiTables& tables,
                 const double* deviation, double* chi);

#endif // ALKALICHI_CUDA_SLAB_H
