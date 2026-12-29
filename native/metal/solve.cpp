// Tier-2 plane slab solve on the Apple GPU (ak_slab_solve of alkalichi/metal.h): per class,
// float32 restarted GMRES on the device with the host control of native/cpu/gmres_control.h (each
// Arnoldi step is one command buffer: the operator, the dots, their coefficients and the update;
// a class's first step is in its start's, which forms scale_0 on the device). A class of a solve
// with device acceptance and restart <= PIPELINED_RESTART takes pipelined steps instead
// (PipelinedClass): one sweep both orthogonalises and forms the operator's next input, and the
// class ends on its true residual.
// A class whose float32 residual (the one GMRES ended on: formed from its Krylov basis, or its
// true one) passes device_bound is accepted on the device; any other has r = b - A delta formed in
// float64 with one application of the CPU transport slab (slab.h), overlapped with the device's
// next class; the classes that fail that check get correction solves A M e = r / |r|, delta += |r|
// M e in further passes over the lanes. A float64 state started at a tolerance the device margin
// rules out (at most DEVICE_MARGIN) takes r of its start before the solve, so its first solve is
// already that correction. A corrected float64 state is accepted by correction_bound, with no
// second float64 residual.
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <future>
#include <numeric>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "checks.h"
#include "class_starts.h"
#include "export.h"
#include "gmres_control.h"
#include "lit_fft.h"
#include "pool.h"
#include "radial.h"
#include "slab.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t CONVERT_CHUNK = 1 << 16; // elements per pool chunk of a state conversion
// Elements of a class start summed at a time on the stack: 8 KiB of doubles, in L1, so that the
// loops vectorize (the compiler cannot tell the terms from the output).
constexpr int64_t START_BLOCK = 1024;
constexpr int64_t CHI_ROWS = 4; // window rows per pool chunk of the chi readout
// report->stage_ms (metal.h): class solves on the GPU and around it, checks, exposed checks,
// setup, readout.
constexpr int STAGE_GPU = 0, STAGE_HOST = 1, STAGE_CHECK = 2, STAGE_EXPOSED = 3, STAGE_SETUP = 4,
              STAGE_READOUT = 5;
static_assert(STAGE_READOUT + 1 == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");
// Per lane, float32 solutions in flight (the device's and the check's) and initial states (the last
// class's, read by encode_advance, the device's, and the next class's, formed during it).
constexpr int32_t SLOTS = 2, START_SLOTS = 3;
// rows of the host coefficients buffer; C_AHEAD follows C_UPDATE (slab.metal arnoldi reads both)
constexpr int C_CORRECT = 0, C_FORMED = 1, C_ONE = 2, C_UPDATE = 3, C_AHEAD = 4;
constexpr int C_ROWS = C_AHEAD + 1;
// Float vectors of n that a solve's sweeps move, each distinct vector counted once per command
// buffer (report->sweep_bytes): cold start b read, y, delta and U_0 written; warm start b and the
// start read, y and delta written, U_0 written and then read and written by the update; an
// Arnoldi step reads its k + 1 basis vectors twice (dots, update) and w three times (the dots,
// the update's read and write); a correction reads `count` vectors and y, writes y; a formed
// residual reads count + 1 vectors and y, writes r and delta; a true residual reads b and
// reads and writes U_0. Pipelined (PipelinedClass): the dots of A M U_0 read U_0 and it; a step
// reads its k + 1 basis vectors once, A M U_k and A M A M U_k, and writes U_(k + 1) and
// A M U_(k + 1); a cycle's last step reads the k + 1 vectors and A M U_k. The advance of the class
// starts reads delta and the initial, and reads and writes the `top` differences.
constexpr int64_t MOVED_COLD_START = 4, MOVED_WARM_START = 6, MOVED_STEP_W = 3, MOVED_CORRECT_Y = 2,
                  MOVED_FORMED_FIXED = 3, MOVED_RESIDUAL = 3, MOVED_PRIME = 2, MOVED_ARNOLDI = 4,
                  MOVED_LAST = 1, MOVED_ADVANCE = 2;
// Largest restart of a pipelined solve: the pipelined Arnoldi relation's float32 drift compounds
// over a cycle's steps. A cold 128^2 class's true residual over its estimate at a cycle's end is
// 1.003 median and 1.61 at most with restart 15, 15.8 median with restart 30, where the pipelined
// solve takes 1.27x the native calls at tolerance 1e-5 (stock 1.03x) and a cold 256^2 solve is
// 3-6 % slower than the classical one, 3-7 % faster with restart 15 (M3 Max, 2026-12-12).
constexpr int32_t PIPELINED_RESTART = 15;
static_assert(PIPELINED_RESTART <= ARNOLDI_DOTS,
              "slab.metal has an arnoldi instance for every pipelined count");
constexpr int64_t DWELL_TRIPS = 1;   // command buffers of the dwell time (slab.cpp dwell_time)
constexpr double BYTES_PER_MB = 1e6; // ak_metal_stats.device_mb is in MB of 1e6 bytes (metal.h)
// Relative margin taken off the residual's reference tau |m (S - S0) p_th|: tau is the device's
// float32 dwell time, within 1.6e-7 of the CPU's float64 one on Gaussian, vortex and speckled
// beams at 128^2 to 512^2 (benchmarks/profiles/2026-12-03-metal-solve.md, "Float32 error"), 60x
// below this, so the reported residual bounds the float64 one from above.
constexpr double TAU_MARGIN = 1e-5;
constexpr int64_t CHECK_ROWS = 4; // box rows per pool chunk of the check's host pass
// The lanes of ak_metal_options.lanes 0 (default_lanes): {largest g P, lanes}, then
// LARGE_GRID_LANES (LARGE_GRID_CHAINED_LANES when chained). 4, 3 and 2 lanes were the fastest at g
// P = 253065, 1013105 and 4053465 (warm march slabs, M3 Max); the bounds are the geometric means of
// those lengths, nothing between them measured.
struct GridLanes {
    int64_t length;
    int32_t lanes;
};
constexpr GridLanes GRID_LANES[] = {{506341, 4}, {2026471, 3}};
constexpr int32_t LARGE_GRID_LANES = 2;
// Classes start from the ones solved before them (class_starts.h) only when the slab's own start
// has fewer terms than this: a cold start or the previous slab's deviation. 1st to 4th slab of a
// march, without and with: 650, 277, 151, 122 and 370, 214, 162, 150 ms (99 classes, 256^2, M3 Max,
// benchmarks/profiles/2026-12-22-metal-class-starts.md): an extrapolated start's error is noise
// from class to class.
constexpr int32_t EXTRAPOLATED_TERMS = 2;
// The lanes past GRID_LANES of such a chained solve: each lane solves its first class from no
// other. 122 ms on one lane against 153 on two (cold, 512^2, 6 classes).
constexpr int32_t LARGE_GRID_CHAINED_LANES = 1;
// Host threads of a lane's pixel inverses behind the class before: more delay that class's round
// trips. 512^2 pixels, 189779 inverses: 389, 376 and 379 ms on 1, 4 and 8 threads, 386 on 16 (M3
// Max).
constexpr int32_t AHEAD_THREADS = 4;
// Interleaved sums of norm_of: one 512-bit row of doubles, four NEON registers.
constexpr int64_t NORM_SUMS = 8;

std::mutex g_options_lock;
ak_metal_options g_options{1, 0, 1.0, 0, 0};

ak_metal_options options() {
    std::lock_guard<std::mutex> lock(g_options_lock);
    return g_options;
}

// A solve's device vectors (float32, shared storage) and the check's float64 scratch, kept on the
// slab between solves of one restart: allocating and zeroing them cost more than a warm 512^2
// class.
struct Vectors {
    int32_t lane;              // its box (MetalSlab::box)
    int64_t n, groups, stride; // stride: dots per group, the basis's and w . w
    Buffer basis;              // [restart + 1][n] U_i
    Buffer b[SLOTS]; // per slot: a class's right-hand side, a correction's written behind the class
                     // before
    Buffer y, stored;
    Buffer start[START_SLOTS]; // per slot: a class's initial over its device_scale, 0 when cold
    int32_t top;               // class_starts.h start_cap
    Buffer differences;        // [top][n] class_starts.h, over the next class's device_scale
    Buffer order;              // [1] uint32, the order of the next class's start
    Buffer delta[SLOTS];
    Buffer partial;     // [groups][stride] dots
    Buffer norms;       // [groups] w . w of an update
    Buffer start_norms; // [groups] the start's |U_0|^2: b . b cold, |A M y - b|^2 warm
    Buffer scales;      // [restart + 1] scale_i
    Buffer coeffs;      // [restart + 1] device coefficients
    Buffer ahead;       // [n] A M U_k, formed ahead of pipelined step k (PipelinedClass)
    Buffer host_c;      // [C_ROWS][restart + 2] host coefficients
    // [restart][restart + 1] column i: A M U_i = sum_(j <= i + 1) relation_ji U_j (PipelinedClass)
    std::vector<double> relation;
    Buffer drive; // [V][n_nodes][n_defect][g] D_k = (S_k - S0) p_th (drive_table), by lane_vectors
    std::vector<double> u, out; // [n] the check's transport input and output (Checker)
    PixelInverses inverses;     // the last prepared class's, float64
    // per slot, a class's pixel inverses: filled while the device solves the class of the other
    std::array<DeviceInverses, SLOTS> exact;

    Owned<MTL::SharedEvent> event; // signalled after each of the lane's command buffers
    uint64_t signalled = 0;        // the event's last value
    Vectors(const MetalSlab& s, int32_t restart, int32_t lane_)
        : lane(lane_), n(s.n_ground * s.pixels), groups((n + SWEEP_CHUNK - 1) / SWEEP_CHUNK),
          stride(restart + 2), top(start_cap(four_nodes(s))), u(static_cast<std::size_t>(n)),
          out(u.size()),
          relation(static_cast<std::size_t>(restart) * static_cast<std::size_t>(restart + 1)),
          exact{DeviceInverses(s.device), DeviceInverses(s.device)} {
        const auto f = sizeof(float), un = static_cast<std::size_t>(n);
        const auto ug = static_cast<std::size_t>(groups), us = static_cast<std::size_t>(stride);
        basis = shared_buffer(s.device, (us - 1) * un * f);
        for (Buffer& d : b) {
            d = shared_buffer(s.device, un * f);
        }
        y = shared_buffer(s.device, un * f);
        stored = shared_buffer(s.device, un * f);
        for (Buffer& d : start) {
            d = shared_buffer(s.device, un * f);
        }
        differences = shared_buffer(s.device, static_cast<std::size_t>(top) * un * f);
        order = shared_buffer(s.device, sizeof(uint32_t));
        for (Buffer& d : delta) {
            d = shared_buffer(s.device, un * f);
        }
        partial = shared_buffer(s.device, ug * us * f);
        norms = shared_buffer(s.device, ug * f);
        start_norms = shared_buffer(s.device, ug * f);
        scales = shared_buffer(s.device, us * f);
        coeffs = shared_buffer(s.device, us * f);
        ahead = shared_buffer(s.device, un * f);
        host_c = shared_buffer(s.device, C_ROWS * us * f);
        drive = shared_buffer(s.device, 0);
        host<float>(host_c)[C_ONE * stride] = 1.0f;
        event = Owned(s.device->newSharedEvent());
        if (event.get() == nullptr) {
            throw Failure{AK_E_DEVICE};
        }
    }
    double bytes() const {
        double total = 0.0;
        for (const Buffer* buffer :
             {&basis,       &b[0],        &b[1],   &y,        &stored,   &start[0], &start[1],
              &start[2],    &differences, &order,  &delta[0], &delta[1], &partial,  &norms,
              &start_norms, &scales,      &coeffs, &ahead,    &host_c,   &drive}) {
            total += static_cast<double>(buffer->get()->length());
        }
        return total + exact[0].bytes() + exact[1].bytes();
    }
};

// Class v's pixel inverses into vec.exact[slot], after finish_prepare at tau.
void prepare_inverses(const MetalSlab& s, Vectors& vec, int64_t v, int64_t slot, double tau,
                      int32_t threads) {
    pixel_inverses(s, v, tau, threads, vec.inverses);
    store_inverses(s, std::span(&vec.inverses, 1), threads,
                   vec.exact[static_cast<std::size_t>(slot)]);
}

// Counters of one solve's device work; its command buffers' GPU ms are read after the lanes
// (harvest), off the round trips.
struct Tally {
    int64_t calls = 0, trips = 0, moved = 0; // moved: float vectors of n read or written by sweeps
    double gpu_ms = 0.0;
    std::vector<Owned<MTL::CommandBuffer>> committed; // GPU ms not yet in gpu_ms
};

// One round trip on the lane of `vec`.
void run(Batch& batch, Vectors& vec, Tally& tally) {
    tally.committed.push_back(batch.run(vec.event.get(), ++vec.signalled));
    ++tally.trips;
}

// Adds the GPU ms of the tally's command buffers to gpu_ms.
void harvest(Tally& tally) {
    for (const Owned<MTL::CommandBuffer>& buffer : tally.committed) {
        tally.gpu_ms += gpu_ms(buffer.get());
    }
    tally.committed.clear();
}

double sum_column(const Buffer& b, int64_t groups, int64_t stride, int64_t column) {
    const float* values = host<float>(b);
    double sum = 0.0;
    for (int64_t g = 0; g < groups; ++g) {
        sum += values[g * stride + column];
    }
    return sum;
}

// w -= sum_(i < count) c_i vectors_i, or w = -sum (assign); w . w per chunk into `norms`.
void encode_update(Batch& batch, const MetalSlab& s, const Vectors& vec, MTL::Buffer* vectors,
                   MTL::Buffer* c, std::size_t c_at, MTL::Buffer* w, std::size_t w_at,
                   int64_t count, bool assign, MTL::Buffer* norms) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto n = static_cast<uint32_t>(vec.n);
    const uint32_t mode[2] = {static_cast<uint32_t>(count), assign ? 1u : 0u};
    e->setComputePipelineState(s.kernels->update.get());
    e->setBuffer(vectors, 0, 0);
    e->setBytes(&n, sizeof(n), 1);
    e->setBuffer(c, c_at, 2);
    e->setBuffer(w, w_at, 3);
    e->setBuffer(norms, 0, 4);
    e->setBytes(mode, sizeof(mode), 5);
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(vec.groups), 1, 1),
                            MTL::Size(SWEEP_THREADS, 1, 1));
}

// partial[group][i] = U_i . w for i < count in blocks of DOT_BLOCK, and w . w at stride - 1.
void encode_dots(Batch& batch, const MetalSlab& s, const Vectors& vec, int64_t count,
                 MTL::Buffer* w, std::size_t w_at) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto n = static_cast<uint32_t>(vec.n);
    for (int64_t first = 0; first < count; first += DOT_BLOCK) {
        const int64_t block = std::min<int64_t>(DOT_BLOCK, count - first);
        const uint32_t layout[4] = {static_cast<uint32_t>(first), static_cast<uint32_t>(vec.stride),
                                    first == 0 ? 1u : 0u, static_cast<uint32_t>(vec.stride - 1)};
        e->setComputePipelineState(s.kernels->dots[block - 1].get());
        e->setBuffer(vec.basis.get(), 0, 0);
        e->setBytes(&n, sizeof(n), 1);
        e->setBuffer(w, w_at, 2);
        e->setBuffer(vec.partial.get(), 0, 3);
        e->setBytes(layout, sizeof(layout), 4);
        e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(vec.groups), 1, 1),
                                MTL::Size(SWEEP_THREADS, 1, 1));
    }
}

// coeffs = the dots' update coefficients, with scales (slab.metal coefficients).
void encode_coefficients(Batch& batch, const MetalSlab& s, const Vectors& vec, int64_t count) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const uint32_t layout[2] = {static_cast<uint32_t>(vec.groups),
                                static_cast<uint32_t>(vec.stride)};
    e->setComputePipelineState(s.kernels->coefficients.get());
    e->setBuffer(vec.partial.get(), 0, 0);
    e->setBytes(layout, sizeof(layout), 1);
    e->setBuffer(vec.scales.get(), 0, 2);
    e->setBuffer(vec.coeffs.get(), 0, 3);
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(count), 1, 1),
                            MTL::Size(SIMD_WIDTH, 1, 1));
}

// One pipelined Arnoldi step over `count` basis vectors (slab.metal arnoldi): its coefficients in
// host_c rows C_UPDATE and C_AHEAD, `scale` = {s, sa}; without a step after it if `last`.
void encode_arnoldi(Batch& batch, const MetalSlab& s, const Vectors& vec, int64_t count, bool last,
                    const std::array<float, 2>& scale) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto n = static_cast<uint32_t>(vec.n);
    const uint32_t layout[2] = {static_cast<uint32_t>(vec.stride), last ? 1u : 0u};
    e->setComputePipelineState(s.kernels->arnoldi[count - 1].get());
    e->setBuffer(vec.basis.get(), 0, 0);
    e->setBytes(&n, sizeof(n), 1);
    e->setBuffer(vec.host_c.get(), C_UPDATE * vec.stride * sizeof(float), 2);
    e->setBuffer(vec.ahead.get(), 0, 3);
    e->setBuffer(vec.partial.get(), 0, 4);
    e->setBuffer(vec.norms.get(), 0, 5);
    e->setBytes(layout, sizeof(layout), 6);
    e->setBytes(scale.data(), sizeof(float) * scale.size(), 7);
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(vec.groups), 1, 1),
                            MTL::Size(SWEEP_THREADS, 1, 1));
}

// scales[0] = sign / |U_0| from the start's |U_0|^2 per chunk (slab.metal start_scale).
void encode_start_scale(Batch& batch, const MetalSlab& s, const Vectors& vec, float sign) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto groups = static_cast<uint32_t>(vec.groups);
    e->setComputePipelineState(s.kernels->start_scale.get());
    e->setBuffer(vec.start_norms.get(), 0, 0);
    e->setBytes(&groups, sizeof(groups), 1);
    e->setBytes(&sign, sizeof(sign), 2);
    e->setBuffer(vec.scales.get(), 0, 3);
    e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(SIMD_WIDTH, 1, 1));
}

void encode_fill(Batch& batch, const MetalSlab& s, MTL::Buffer* out, int64_t n) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto count = static_cast<uint32_t>(n);
    const float zero = 0.0f;
    e->setComputePipelineState(s.kernels->fill.get());
    e->setBuffer(out, 0, 0);
    e->setBytes(&count, sizeof(count), 1);
    e->setBytes(&zero, sizeof(zero), 2);
    e->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(SWEEP_THREADS, 1, 1));
}

void encode_copy(Batch& batch, const MetalSlab& s, MTL::Buffer* in, MTL::Buffer* out, int64_t n) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const auto count = static_cast<uint32_t>(n);
    e->setComputePipelineState(s.kernels->copy.get());
    e->setBuffer(in, 0, 0);
    e->setBuffer(out, 0, 1);
    e->setBytes(&count, sizeof(count), 2);
    e->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(SWEEP_THREADS, 1, 1));
}

// b = m G * [m (S - S0) p_th] of class v.
void encode_rhs(Batch& batch, const MetalSlab& s, const Vectors& vec, int64_t v, MTL::Buffer* b) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v);
    const uint32_t keep = 0;
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(s.node_index.get(), 0, 2);
    e->setBuffer(s.node_weight.get(), 0, 3);
    e->setBuffer(vec.drive.get(), 0, 4);
    e->setBuffer(s.box[vec.lane].get(), 0, 5);
    e->setBuffer(s.defect_weight.get(), 0, 6);
    e->setBuffer(s.pixel_order.get(), 0, 7);
    dispatch_pixels(batch, s, s.kernels->drive.get());
    encode_transform(batch, s, vec.lane);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(vec.stored.get(), 0, 2); // unread
    e->setBuffer(s.box[vec.lane].get(), 0, 3);
    e->setBuffer(b, 0, 4);
    e->setBytes(&keep, sizeof(keep), 5);
    e->setBuffer(s.pixel_order.get(), 0, 6);
    dispatch_pixels(batch, s, s.kernels->drain.get());
}

// The place of a class on its lane: `solved` classes before it, `chained` if it starts from them,
// `ratio` the last one's device_scale over its own, `cold` without an initial.
struct Turn {
    int64_t solved = 0;
    bool chained = false;
    float ratio = 1.0f;
    bool cold = true;
};

// The differences and the order of the turn's start, from the last class (class_starts.h).
void encode_advance(Batch& batch, const MetalSlab& s, const Vectors& vec, const Turn& turn) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const int64_t last = turn.solved - 1;
    const auto groups = static_cast<uint32_t>(vec.groups), top = static_cast<uint32_t>(vec.top);
    const auto stride = static_cast<uint32_t>(vec.stride);
    const uint32_t sweep[3] = {static_cast<uint32_t>(vec.n), stride, top};
    e->setComputePipelineState(s.kernels->advance_start.get());
    e->setBuffer(vec.delta[last % SLOTS].get(), 0, 0);
    e->setBuffer(vec.start[last % START_SLOTS].get(), 0, 1);
    e->setBuffer(vec.differences.get(), 0, 2);
    e->setBuffer(vec.partial.get(), 0, 3);
    e->setBytes(sweep, sizeof(sweep), 4);
    e->setBytes(&turn.ratio, sizeof(turn.ratio), 5);
    e->dispatchThreadgroups(MTL::Size(groups, 1, 1), MTL::Size(SWEEP_THREADS, 1, 1));
    const uint32_t choice[4] = {groups, stride, static_cast<uint32_t>(turn.solved), top};
    const uint32_t cold = turn.cold ? 1 : 0;
    const auto gain = static_cast<float>(START_GAIN);
    e->setComputePipelineState(s.kernels->next_order.get());
    e->setBuffer(vec.partial.get(), 0, 0);
    e->setBytes(choice, sizeof(choice), 1);
    e->setBytes(&cold, sizeof(cold), 2);
    e->setBytes(&gain, sizeof(gain), 3);
    e->setBuffer(vec.order.get(), 0, 4);
    e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(SIMD_WIDTH, 1, 1));
}

// y = M^-1 start of class v (start[slot] extrapolated; `exact` its pixel inverses) up to the
// interpolation (slab.metal warm).
void encode_warm(Batch& batch, const MetalSlab& s, const Vectors& vec, int64_t v,
                 const DeviceInverses& exact, int32_t slot, float tau) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v, exact);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(s.node_index.get(), 0, 2);
    e->setBuffer(s.node_weight.get(), 0, 3);
    e->setBuffer(s.inverse32.get(), 0, 4);
    e->setBuffer(s.outside32.get(), 0, 5);
    e->setBytes(&tau, sizeof(tau), 6);
    e->setBuffer(vec.start[slot].get(), 0, 7);
    e->setBuffer(vec.y.get(), 0, 8);
    e->setBuffer(s.defect_weight.get(), 0, 9);
    e->setBuffer(s.pixel_order.get(), 0, 10);
    e->setBuffer(s.generator32.get(), 0, 11);
    e->setBuffer(vec.differences.get(), 0, 12);
    e->setBuffer(vec.order.get(), 0, 13);
    e->setBuffer(exact.slot.get(), 0, 14);
    dispatch_pixels(batch, s, s.kernels->warm.get());
}

// The device side of gmres_control.h for class v on vec's lane, at its `turn`: delta = M y.
// `drive`: the device forms b, class v's right-hand side; else the host wrote it (a correction).
class DeviceClass {
  public:
    DeviceClass(const MetalSlab& s, Vectors& vec, Tally& tally, int64_t v, const Turn& turn,
                bool drive, float tau)
        : s_(s), vec_(vec), tally_(tally), v_(v), turn_(turn), drive_(drive), tau_(tau) {}

    // Also step 0 of the first cycle, with the device's scale_0 = sign / |U_0| (gmres_class's sign:
    // -1 warm, 1 cold), which the next step(0) takes. A class whose start meets the tolerance does
    // not use that step.
    double start(bool warm) {
        Batch batch(s_);
        encode_start(batch, warm);
        encode_step(batch, 0);
        run(batch, vec_, tally_);
        tally_.moved += (warm ? MOVED_WARM_START : MOVED_COLD_START) + 2 + MOVED_STEP_W; // step 0's
        stepped_ = true;
        return std::sqrt(sum_column(vec_.start_norms, vec_.groups, 1, 0));
    }

    void zero_delta() {
        Batch batch(s_);
        advance(batch);
        encode_fill(batch, s_, delta(), vec_.n);
        run(batch, vec_, tally_);
    }

    GmresStep step(int64_t k, double* scale, double* h) {
        float* scales = host<float>(vec_.scales);
        if (k == 0 && stepped_) {
            scale[0] = scales[0]; // the start ran this step with the device's scale_0
            stepped_ = false;
        } else {
            for (int64_t i = 0; i <= k; ++i) {
                scales[i] = static_cast<float>(scale[i]);
                scale[i] = scales[i];
            }
            Batch batch(s_);
            encode_step(batch, k);
            run(batch, vec_, tally_);
            tally_.moved += 2 * (k + 1) + MOVED_STEP_W;
        }
        for (int64_t i = 0; i <= k; ++i) {
            h[i] = scale[i] * sum_column(vec_.partial, vec_.groups, vec_.stride, i);
        }
        return {std::sqrt(sum_column(vec_.partial, vec_.groups, vec_.stride, vec_.stride - 1)),
                std::sqrt(sum_column(vec_.norms, vec_.groups, 1, 0))};
    }

    std::optional<double> finish(int64_t count, const double* correct, const double* formed) {
        float* c = host<float>(vec_.host_c);
        std::copy(correct, correct + count, c + C_CORRECT * vec_.stride);
        Batch batch(s_);
        const std::size_t f = sizeof(float);
        encode_update(batch, s_, vec_, vec_.basis.get(), vec_.host_c.get(),
                      C_CORRECT * vec_.stride * f, vec_.y.get(), 0, count, false, vec_.norms.get());
        if (formed != nullptr) {
            std::copy(formed, formed + count + 1, c + C_FORMED * vec_.stride);
            encode_update(batch, s_, vec_, vec_.basis.get(), vec_.host_c.get(),
                          C_FORMED * vec_.stride * f, vec_.stored.get(), 0, count + 1, true,
                          vec_.norms.get());
            encode_precondition(batch, s_, v_, exact(), vec_.y.get(), delta(), 0);
        }
        run(batch, vec_, tally_);
        tally_.moved +=
            count + MOVED_CORRECT_Y + (formed != nullptr ? count + 1 + MOVED_FORMED_FIXED : 0);
        if (formed == nullptr) {
            return std::nullopt;
        } else {
            return std::sqrt(sum_column(vec_.norms, vec_.groups, 1, 0));
        }
    }

    double residual() {
        Batch batch(s_);
        encode_residual(batch, vec_.norms.get());
        run(batch, vec_, tally_);
        tally_.moved += MOVED_RESIDUAL;
        return std::sqrt(sum_column(vec_.norms, vec_.groups, 1, 0));
    }

  protected:
    std::size_t at(int64_t i) const { return static_cast<std::size_t>(i * vec_.n) * sizeof(float); }
    MTL::Buffer* delta() const { return vec_.delta[turn_.solved % SLOTS].get(); }
    MTL::Buffer* rhs() const { return vec_.b[turn_.solved % SLOTS].get(); }
    const DeviceInverses& exact() const {
        return vec_.exact[static_cast<std::size_t>(turn_.solved % SLOTS)];
    }

    // encode_advance after the first class of a chained lane: once per class, by start(true) or
    // zero_delta.
    void advance(Batch& batch) {
        if (turn_.solved > 0 && turn_.chained) {
            encode_advance(batch, s_, vec_, turn_);
            tally_.moved += MOVED_ADVANCE + 2 * vec_.top;
        }
    }

    // The class's drive (if drive_) and U_0 = b (cold) or A M y - b (warm), with |U_0|^2 per chunk
    // in start_norms and scales[0] = sign / |U_0|.
    void encode_start(Batch& batch, bool warm) {
        if (drive_) {
            encode_rhs(batch, s_, vec_, v_, rhs());
        }
        MTL::Buffer* b = rhs();
        if (warm) {
            advance(batch);
            encode_warm(batch, s_, vec_, v_, exact(),
                        static_cast<int32_t>(turn_.solved % START_SLOTS), tau_);
            encode_residual(batch, vec_.start_norms.get());
        } else {
            encode_update(batch, s_, vec_, b, vec_.coeffs.get(), 0, b, 0, 0, false,
                          vec_.start_norms.get());
            encode_fill(batch, s_, vec_.y.get(), vec_.n);
            encode_fill(batch, s_, delta(), vec_.n);
            encode_copy(batch, s_, b, vec_.basis.get(), vec_.n);
        }
        encode_start_scale(batch, s_, vec_, warm ? -1.0f : 1.0f);
    }

    // U_0 = A M y - b, delta = M y; |U_0|^2 per chunk into `norms`.
    void encode_residual(Batch& batch, MTL::Buffer* norms) {
        encode_operator(batch, s_, v_, exact(), vec_.y.get(), 0, 1.0f, delta(), 0, vec_.basis.get(),
                        0, vec_.lane);
        encode_update(batch, s_, vec_, rhs(), vec_.host_c.get(),
                      C_ONE * vec_.stride * sizeof(float), vec_.basis.get(), 0, 1, false, norms);
        ++tally_.calls;
    }

    // Arnoldi step k (gmres_control.h step) with scales[k] as the device reads it.
    void encode_step(Batch& batch, int64_t k) {
        const std::size_t w_at = at(k + 1);
        encode_operator(batch, s_, v_, exact(), vec_.basis.get(), at(k), vec_.scales.get(),
                        static_cast<std::size_t>(k) * sizeof(float), vec_.stored.get(), 0,
                        vec_.basis.get(), w_at, vec_.lane);
        encode_dots(batch, s_, vec_, k + 1, vec_.basis.get(), w_at);
        encode_coefficients(batch, s_, vec_, k + 1);
        encode_update(batch, s_, vec_, vec_.basis.get(), vec_.coeffs.get(), 0, vec_.basis.get(),
                      w_at, k + 1, false, vec_.norms.get());
        ++tally_.calls;
    }

    const MetalSlab& s_;
    Vectors& vec_;
    Tally& tally_;
    int64_t v_;
    Turn turn_;
    bool drive_;
    float tau_;
    bool stepped_ = false; // the start ran step 0
};

// A class of GMRES with pipelined Arnoldi steps (Ghysels et al. 2013, p(1)-GMRES), the operations
// of gmres_control.h: A M U_k is in `ahead` with its dots against U_0 .. U_k (formed by step k - 1,
// the start, or, after a restart, a round trip of step 0's own); the operator forms A M A M U_k
// into U_(k+1), then one sweep (slab.metal arnoldi) forms U_(k+1) and, by the relation of the steps
// before, A M U_(k+1) with its dots: the basis is read once a step, against twice by DeviceClass,
// and the dots need no coefficients kernel. A cycle's last step only measures U_(k+1). The class
// ends on its true residual: one formed from the basis would rest on the pipelined relation, whose
// float32 error compounds over a cycle.
class PipelinedClass : public DeviceClass {
  public:
    using DeviceClass::DeviceClass;

    // Also the first cycle's A M U_0 with its dots and the device's scale_0 (DeviceClass::start).
    double start(bool warm) {
        Batch batch(s_);
        encode_start(batch, warm);
        encode_prime(batch);
        run(batch, vec_, tally_);
        tally_.moved += (warm ? MOVED_WARM_START : MOVED_COLD_START) + MOVED_PRIME;
        primed_ = true;
        return std::sqrt(sum_column(vec_.start_norms, vec_.groups, 1, 0));
    }

    GmresStep step(int64_t k, double* scale, double* h) {
        if (k == 0 && primed_) {
            scale[0] = host<float>(vec_.scales)[0]; // the start formed scale_0 on the device
        } else {
            for (int64_t i = 0; i <= k; ++i) {
                scale[i] = static_cast<float>(scale[i]);
            }
        }
        if (k == 0 && !primed_) {
            Batch batch(s_);
            encode_prime(batch);
            run(batch, vec_, tally_);
            tally_.moved += MOVED_PRIME;
        }
        primed_ = false;
        const double before =
            std::abs(scale[k]) *
            std::sqrt(sum_column(vec_.partial, vec_.groups, vec_.stride, vec_.stride - 1));
        const bool last = k + 3 == vec_.stride; // k + 1 = restart: U_(k+1) ends the cycle
        const std::array<float, 2> sweep = project(k, scale, h);
        Batch batch(s_);
        if (!last) {
            encode_operator(batch, s_, v_, exact(), vec_.ahead.get(), 0, 1.0f, vec_.stored.get(), 0,
                            vec_.basis.get(), at(k + 1), vec_.lane);
            ++tally_.calls;
        }
        encode_arnoldi(batch, s_, vec_, k + 1, last, sweep);
        run(batch, vec_, tally_);
        tally_.moved += k + 1 + (last ? MOVED_LAST : MOVED_ARNOLDI);
        return {before, std::sqrt(sum_column(vec_.norms, vec_.groups, 1, 0))};
    }

    // y -= sum_i correct_i U_i; never a formed residual (nullopt): gmres_class then has the
    // operator form the true one.
    std::optional<double> finish(int64_t count, const double* correct, const double* /*formed*/) {
        std::copy(correct, correct + count, host<float>(vec_.host_c) + C_CORRECT * vec_.stride);
        Batch batch(s_);
        encode_update(batch, s_, vec_, vec_.basis.get(), vec_.host_c.get(),
                      C_CORRECT * vec_.stride * sizeof(float), vec_.y.get(), 0, count, false,
                      vec_.norms.get());
        run(batch, vec_, tally_);
        tally_.moved += count + MOVED_CORRECT_Y;
        return std::nullopt;
    }

  private:
    // ahead = A M U_0 (unscaled) and its dots: U_0 . ahead, ahead . ahead.
    void encode_prime(Batch& batch) {
        encode_operator(batch, s_, v_, exact(), vec_.basis.get(), 0, 1.0f, vec_.stored.get(), 0,
                        vec_.ahead.get(), 0, vec_.lane);
        encode_dots(batch, s_, vec_, 1, vec_.ahead.get(), 0);
        ++tally_.calls;
    }

    // h_i = scale_i scale_k p_i from the dots p_i = U_i . A M U_k (i <= k), relation column k and
    // the sweep's coefficients (hessenberg.h pipelined_step): host_c row C_UPDATE scale_k a_j, row
    // C_AHEAD scale_k g_j. Returns {scale_k, scale_k a_k} (slab.metal arnoldi).
    std::array<float, 2> project(int64_t k, const double* scale, double* h) {
        const auto count = static_cast<std::size_t>(k + 1);
        const int64_t ld = vec_.stride - 1; // restart + 1
        std::vector<double> p(count), g(count);
        for (std::size_t i = 0; i < count; ++i) {
            p[i] = sum_column(vec_.partial, vec_.groups, vec_.stride, static_cast<int64_t>(i));
            h[i] = scale[i] * scale[k] * p[i];
        }
        pipelined_step(k, scale, p.data(), ld, vec_.relation.data(), g.data());
        const double* a = vec_.relation.data() + k * ld;
        float* update = host<float>(vec_.host_c) + C_UPDATE * vec_.stride;
        float* ahead = host<float>(vec_.host_c) + C_AHEAD * vec_.stride;
        for (std::size_t j = 0; j < count; ++j) {
            update[j] = static_cast<float>(scale[k] * a[j]);
            ahead[j] = static_cast<float>(scale[k] * g[j]);
        }
        return {static_cast<float>(scale[k]), static_cast<float>(scale[k] * a[k])};
    }

    bool primed_ = false; // the start formed A M U_0 and scale_0
};

int64_t convert_chunks(int64_t n) { return (n + CONVERT_CHUNK - 1) / CONVERT_CHUNK; }

// Chunk c of out = in (rounded to float32).
void narrow_chunk(const double* in, float* out, int64_t n, int64_t c) {
    const int64_t end = std::min(n, (c + 1) * CONVERT_CHUNK);
    for (int64_t i = c * CONVERT_CHUNK; i < end; ++i) {
        out[i] = static_cast<float>(in[i]);
    }
}

// Chunk c of out = scale * in, or out += scale in (summed in float64, rounded to the state's T) if
// `add`.
template <typename T>
void widen_chunk(const float* in, T* out, int64_t n, bool add, double scale, int64_t c) {
    const int64_t end = std::min(n, (c + 1) * CONVERT_CHUNK);
    for (int64_t i = c * CONVERT_CHUNK; i < end; ++i) {
        const double scaled = scale * static_cast<double>(in[i]);
        out[i] = static_cast<T>(add ? out[i] + scaled : scaled);
    }
}

} // namespace

void narrow(const double* in, float* out, int64_t n, int32_t threads) {
    parallel_for(convert_chunks(n), threads, 1,
                 [=](int64_t c, int32_t) { narrow_chunk(in, out, n, c); });
}

template <typename T>
void widen(const float* in, T* out, int64_t n, int32_t threads, bool add, double scale) {
    parallel_for(convert_chunks(n), threads, 1,
                 [=](int64_t c, int32_t) { widen_chunk(in, out, n, add, scale, c); });
}

template void widen<float>(const float*, float*, int64_t, int32_t, bool, double);
template void widen<double>(const float*, double*, int64_t, int32_t, bool, double);

// The four nodes of window pixel w of a slab of four_nodes on a class table of `size` entries per
// node (slab_pixel.h Corners; native/cpu/slab_operator.cpp corners): slab.h.
Corners<double> corners(const MetalSlab& s, const double* table, int64_t size, std::size_t w) {
    if (s.listed) {
        return listed(table, size, s.host_index.data() + CORNERS * w,
                      s.host_defect_weight.data() + CORNERS * w);
    } else {
        return bilinear(table + s.host_index[w] * size, s.n_defect * size, size, s.host_weight[w],
                        s.host_defect_weight[w]);
    }
}

// The first n terms of window pixel w (native/cpu/slab_operator.cpp pixel_terms): slab.h.
Weighted<double> weighted(const MetalSlab& s, const double* table, int64_t size, std::size_t w,
                          int64_t n) {
    return {table + (s.host_index[w] * size), s.n_defect * size,      size, n,
            s.host_defect_weight.data() + w,  s.window_x * s.window_y};
}

// d = m (S - S0) p_th of window pixel w of the class whose drive_table rows are at `table`
// (slab_pixel.h drive on one axis, four nodes or the K terms).
void pixel_drive(const MetalSlab& s, const double* table, std::size_t w, double* d) {
    const int64_t g = s.n_ground;
    if (s.weights) {
        drive(g, weighted(s, table, g, w, s.n_defect), d);
    } else if (four_nodes(s)) {
        drive(g, corners(s, table, g, w), d);
    } else {
        drive(g, table + s.host_index[w] * g, s.host_weight[w], d);
    }
}

namespace {

// The start of a solve: sum_k coefficients[k] terms[k] over the state's T; count 0: cold.
template <typename T> struct Start {
    std::array<const T*, AK_COMBINE_MAX_TERMS> terms{};
    std::array<double, AK_COMBINE_MAX_TERMS> coefficients{};
    int32_t count = 0;
};

// Chunk c of out = sum_k c_k terms[k][at + i] / scale (0 without terms) over n elements: summed in
// float64 and rounded to the state's T, as a start of that one array would be, then divided and
// rounded to Out (a single term of coefficient 1 and scale 1 narrowed or copied exactly).
template <typename T, typename Out>
void start_chunk(const Start<T>& start, int64_t at, double scale, Out* out, int64_t n, int64_t c) {
    const int64_t end = std::min(n, (c + 1) * CONVERT_CHUNK);
    double sum[START_BLOCK];
    for (int64_t begin = c * CONVERT_CHUNK; begin < end; begin += START_BLOCK) {
        const int64_t size = std::min(START_BLOCK, end - begin);
        std::fill(sum, sum + size, 0.0);
        for (int32_t k = 0; k < start.count; ++k) {
            const T* term = start.terms[static_cast<std::size_t>(k)] + at + begin;
            const double weight = start.coefficients[static_cast<std::size_t>(k)];
            for (int64_t i = 0; i < size; ++i) {
                sum[i] += weight * static_cast<double>(term[i]);
            }
        }
        for (int64_t i = 0; i < size; ++i) {
            out[begin + i] = static_cast<Out>(static_cast<double>(static_cast<T>(sum[i])) / scale);
        }
    }
}

// The start of class v (its n elements at v n) over `scale` (device_scale) into out, on `threads`.
template <typename T, typename Out>
void form_start(const Start<T>& start, int64_t v, double scale, Out* out, int64_t n,
                int32_t threads) {
    parallel_for(convert_chunks(n), threads, 1, [&start, v, scale, out, n](int64_t c, int32_t) {
        start_chunk(start, v * n, scale, out, n, c);
    });
}

// The drive strength |(S - S0) p_th| per window pixel [Wx][Wy] over the classes and ground states,
// float64: the map whose dwell time a slab of four_nodes takes (as
// native/cpu/slab_operator.cpp drive_strength). Needs lookup_nodes; table = drive_table.
std::vector<double> drive_strength(const MetalSlab& s, const double* table, int32_t threads) {
    const int64_t g = s.n_ground, wy = s.window_y;
    const int64_t block = s.n_nodes * s.n_defect * g;
    return drive_strength_map(s.window_x, wy, s.n_velocity, g, threads, CHECK_ROWS,
                              [&](int64_t v, int64_t w, double* d) {
                                  pixel_drive(s, table + v * block, static_cast<std::size_t>(w), d);
                              });
}

// sum of d^2 over the window pixels of box row x on the mask, d = m (S - S0) p_th of class v (the
// drive of slab_pixel.h, as the CPU's residual pass native/cpu/slab_operator.cpp add_drive).
double drive_row_squares(const MetalSlab& s, const double* table, int64_t v, int64_t x) {
    const int64_t g = s.n_ground;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t start = std::clamp(s.offset_y, span.start, span.end);
    const int64_t end = std::clamp(s.offset_y + s.window_y, span.start, span.end);
    const double* rows = table + v * s.n_nodes * s.n_defect * g;
    double d[MAX_GROUND];
    double sum = 0.0;
    for (int64_t j = start; j < end; ++j) {
        const auto w = static_cast<std::size_t>((x - s.offset_x) * s.window_y + j - s.offset_y);
        pixel_drive(s, rows, w, d);
        for (int64_t c = 0; c < g; ++c) {
            sum += d[c] * d[c];
        }
    }
    return sum;
}

// Chunk c of r = out - u - delta into out; returns its sum of r^2.
template <typename T>
double residual_chunk(double* out, const double* u, const T* delta, int64_t n, int64_t c) {
    const int64_t end = std::min(n, (c + 1) * CONVERT_CHUNK);
    double sum = 0.0;
    for (int64_t i = c * CONVERT_CHUNK; i < end; ++i) {
        out[i] = out[i] - u[i] - delta[i];
        sum += out[i] * out[i];
    }
    return sum;
}

// Class v's g deviations at packed pixel `at` as chi_term reads them, delta the class's first: a
// float64 state in place (stride pixels), a float32 one widened into `column` (stride 1).
const double* class_pixel(const double* delta, int64_t at, int64_t, int64_t, double*) {
    return delta + at;
}

const double* class_pixel(const float* delta, int64_t at, int64_t pixels, int64_t g,
                          double* column) {
    for (int64_t c = 0; c < g; ++c) {
        column[c] = delta[c * pixels + at];
    }
    return column;
}

// Class v's chi_term (slab_pixel.h) at window pixel w from one readout table, values as chi_term's.
ChiTerm class_term(const MetalSlab& s, const ak_slab_problem& p, const double* readout,
                   const double* values, int64_t stride, int64_t v, std::size_t w) {
    const int64_t g = s.n_ground, n_v = s.n_velocity;
    if (s.weights) {
        return chi_term(g, v, stride, p.thermal, weighted(s, readout, 2 * n_v * g, w, s.n_defect),
                        weighted(s, p.trace, n_v * g, w, s.n_defect), values);
    } else if (four_nodes(s)) {
        return chi_term(g, v, stride, p.thermal, corners(s, readout, 2 * n_v * g, w),
                        corners(s, p.trace, n_v * g, w), values);
    } else {
        const int64_t node = s.host_index[w] * n_v * g;
        return chi_term(g, n_v, v, stride, p.thermal, readout + 2 * node, p.trace + node,
                        s.host_weight[w], values);
    }
}

// Class v's terms at window pixel w added to chi [n_readouts][Wx][Wy] (re, im interleaved), class 0
// starting each sum from 0 as chi_pixel does, float64; values and stride as chi_term's.
void add_class_pixel(const MetalSlab& s, const ak_slab_problem& p, const double* values,
                     int64_t stride, int64_t v, int64_t w, double* chi) {
    const int64_t table = s.n_nodes * s.n_defect * s.n_velocity * s.n_ground; // per readout
    const int64_t map = s.window_x * s.window_y;
    for (int64_t r = 0; r < p.n_readouts; ++r) {
        const ChiTerm term = class_term(s, p, p.readout + 2 * r * table, values, stride, v,
                                        static_cast<std::size_t>(w));
        double* sum = chi + 2 * (r * map + w);
        sum[0] = (v == 0 ? 0.0 : sum[0]) + term.re;
        sum[1] = (v == 0 ? 0.0 : sum[1]) + term.im;
    }
}

// add_class_pixel on a slab of listed nodes, READOUTS_PER_PASS readouts at a time from `readouts`
// (slab_tables.h side_by_side).
void add_listed_pixel(const MetalSlab& s, const ak_slab_problem& p, const double* readouts,
                      const double* values, int64_t stride, int64_t v, int64_t w, double* chi) {
    const int64_t row = s.n_velocity * s.n_ground, map = s.window_x * s.window_y;
    const auto at = static_cast<std::size_t>(w);
    const Corners<double> trace = corners(s, p.trace, row, at);
    for (int64_t first = 0; first < p.n_readouts; first += READOUTS_PER_PASS) {
        const int64_t n = std::min<int64_t>(READOUTS_PER_PASS, p.n_readouts - first);
        const double* tables = readouts + 2 * first * s.n_nodes * row;
        double sum[2 * READOUTS_PER_PASS] = {};
        const Corners<double> rows = corners(s, tables, 2 * n * row, at);
        with_readouts(n, [&]<int N>(std::integral_constant<int, N>) {
            add_chi_terms<N>(s.n_ground, v, stride, p.thermal, rows, n, trace, values, sum);
        });
        for (int64_t r = 0; r < n; ++r) {
            double* out = chi + 2 * ((first + r) * map + w);
            out[0] = (v == 0 ? 0.0 : out[0]) + sum[2 * r];
            out[1] = (v == 0 ? 0.0 : out[1]) + sum[2 * r + 1];
        }
    }
}

// Classes [first, end) of window row wx added to chi in class order: chi_pixel's sum once every
// class is in (as native/cpu/slab_operator.cpp chi_row). readouts: ChiSum's.
template <typename T>
void read_classes_row(const MetalSlab& s, const ak_slab_problem& p, const double* readouts,
                      const T* deviation, int64_t first, int64_t end, double* chi, int64_t wx) {
    const RowSpan& span = s.rows[static_cast<std::size_t>(wx + s.offset_x)];
    const int64_t g = s.n_ground, stride = std::is_same_v<T, double> ? s.pixels : 1;
    double column[MAX_GROUND];
    for (int64_t wy = 0; wy < s.window_y; ++wy) {
        const int64_t j = wy + s.offset_y, w = wx * s.window_y + wy;
        const bool on_mask = j >= span.start && j < span.end;
        for (int64_t v = first; v < end; ++v) {
            const double* values =
                on_mask ? class_pixel(deviation + v * g * s.pixels, span.packed + j - span.start,
                                      s.pixels, g, column)
                        : nullptr;
            if (s.listed) {
                add_listed_pixel(s, p, readouts, values, stride, v, w, chi);
            } else {
                add_class_pixel(s, p, values, stride, v, w, chi);
            }
        }
    }
}

// chi [n_readouts][Wx][Wy] of the deviation summed in class order, a range of classes at a time:
// bit for bit chi_pixel's. Classes [0, read) are in chi; the plane solve adds each class as soon
// as it is final (on the checker's thread, behind the device), the rest after the corrections.
template <typename T> struct ChiSum {
    const MetalSlab& s;
    const ak_slab_problem& p;
    const T* deviation;
    double* chi;
    int32_t threads;
    std::vector<double> readouts; // side_by_side, empty without listed nodes
    int64_t read = 0;

    ChiSum(const MetalSlab& s_, const ak_slab_problem& p_, const T* deviation_, double* chi_,
           int32_t threads_)
        : s(s_), p(p_), deviation(deviation_), chi(chi_), threads(threads_),
          readouts(s_.listed ? side_by_side(s_, p_, threads_) : std::vector<double>{}) {}

    // Adds classes [read, end) in one pass over the window rows on `threads`.
    void through(int64_t end) {
        const int64_t first = read;
        if (first >= end) {
            return;
        }
        parallel_for(s.window_x, threads, CHI_ROWS, [this, first, end](int64_t wx, int32_t) {
            read_classes_row(s, p, readouts.data(), deviation, first, end, chi, wx);
        });
        read = end;
    }
};

// What a lane solves for: a class's own drive from its start, both formed in float32 (DRIVE), or a
// correction of the float64 solution, A M e = r / |r| and delta += |r| M e, with r = b - A delta
// formed in float64: the start's, before the solve (START), or a failed check's (FAILED).
enum class Rhs { DRIVE, START, FAILED };

// A class for a lane to solve. FAILED: r / |r| of its check, dropped once on the device.
struct Task {
    int64_t v;
    std::vector<float> rhs{};
    double r_norm = 0.0; // |r| of a correction
};

// A class off its lane: its float32 solution over `scale`, held until it is widened, added to the
// float64 solution if `add`; `bound`: the residual it is accepted with, NaN to check it.
struct Solved {
    int64_t v;
    const float* delta;
    double scale;
    bool add;
    double bound;
};

// The float64 check of a solve, on `threads`: per class, r = b - A delta with one application of
// the transport slab (slab.h): u = [(gamma_c + S) delta + window (S - S0) p_th] / lambda on the
// host, out = u + m G * (lambda u), so r = m G * [...] - delta = out - u - delta. T: the state's
// float or double.
template <typename T> struct Checker {
    const MetalSlab& s;
    const Vectors& vec;
    std::vector<double>& u;   // [n] the transport slab's input
    std::vector<double>& out; // [n] its output, then r
    T* deviation;
    const double* table; // [V][n_nodes][n_defect][g] D_k in float64 (drive_table)
    double tolerance;
    int32_t threads;
    double tau;                    // the dwell time, s
    std::vector<double> reference; // [V] tau |m (S - S0) p_th| times 1 - TAU_MARGIN (reference_of)
    std::vector<double> residual;  // [V]
    std::vector<double> partial;   // per conversion chunk: sum of r^2
    std::vector<Task> failed;
    std::vector<char> final; // [V] accepted, or checked within the tolerance
    ChiSum<T>& chi;          // each class once final with every class before it
    std::mutex scratch;      // u, out and partial: a lane's START residual or a check
    int64_t checks = 0;
    double check_ms = 0.0, convert_ms = 0.0;
    double start_ms = 0.0; // of the START residuals, under `scratch`
    // overlap: the lanes post solved classes, the checker reports widened ones
    std::mutex lock;
    std::condition_variable changed;
    std::vector<Solved> posted;
    std::size_t expected = 0;  // classes the lanes post in this pass
    std::vector<char> widened; // [V] the pass's solution is in `deviation`
    bool stop = false;
    std::exception_ptr error;

    Checker(const MetalSlab& s_, Vectors& vec_, const double* table_, T* deviation_,
            double tolerance_, int32_t threads_, double tau_, ChiSum<T>& chi_)
        : s(s_), vec(vec_), u(vec_.u), out(vec_.out), deviation(deviation_), table(table_),
          tolerance(tolerance_), threads(threads_), tau(tau_),
          reference(static_cast<std::size_t>(s_.n_velocity), 0.0), residual(reference.size(), 0.0),
          partial(static_cast<std::size_t>(convert_chunks(vec.n))), final(reference.size(), 0),
          chi(chi_), widened(reference.size(), 0) {}

    // Before a pass of `count` classes over the lanes.
    void expect(std::size_t count) {
        posted.clear();
        expected = count;
        std::fill(widened.begin(), widened.end(), 0);
        stop = false;
    }

    // reference[v] = tau |m (S - S0) p_th| (1 - TAU_MARGIN) of class v on `n_threads`, the drive by
    // slab_pixel.h as the CPU's residual pass (native/cpu/slab_operator.cpp add_drive), summed per
    // window row and then in row order (the same at any thread count).
    void reference_of(int64_t v, int32_t n_threads) {
        const int64_t rows = s.window_x;
        std::vector<double> squares(static_cast<std::size_t>(rows), 0.0);
        double* row_sums = squares.data();
        parallel_for(rows, n_threads, CHECK_ROWS, [this, v, row_sums](int64_t x, int32_t) {
            row_sums[x] = drive_row_squares(s, table, v, x + s.offset_x);
        });
        double sum = 0.0;
        for (const double row : squares) {
            sum += row;
        }
        reference[static_cast<std::size_t>(v)] = tau * std::sqrt(sum) * (1.0 - TAU_MARGIN);
    }

    // u of class v on mask rows [x0, x1).
    void transport_input(int64_t v, int64_t x) {
        const int64_t g = s.n_ground, gg = g * g, P = s.pixels;
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        const double* generator = s.generator.data() + v * s.n_nodes * s.n_defect * gg;
        const double* outside = s.outside.data() + v * gg;
        const double* rows = table + v * s.n_nodes * s.n_defect * g;
        const T* delta = deviation + v * vec.n;
        const double scale = 1.0 / s.transport_scale; // a power of 2: exact
        const bool window_row = x >= s.offset_x && x < s.offset_x + s.window_x;
        double y[MAX_GROUND], z[MAX_GROUND], d[MAX_GROUND];
        for (int64_t j = span.start; j < span.end; ++j) {
            const int64_t packed = span.packed + j - span.start;
            const bool in_window = window_row && j >= s.offset_y && j < s.offset_y + s.window_y;
            for (int64_t c = 0; c < g; ++c) {
                y[c] = delta[c * P + packed];
            }
            if (in_window) {
                const auto w =
                    static_cast<std::size_t>((x - s.offset_x) * s.window_y + j - s.offset_y);
                if (s.weights) {
                    matvec_terms<0>(g, weighted(s, generator, gg, w, s.n_defect), y, z);
                } else if (four_nodes(s)) {
                    matvec_corners<0>(g, corners(s, generator, gg, w), y, z);
                } else {
                    matvec_between<0>(g, generator + s.host_index[w] * gg, s.host_weight[w], y, z);
                }
                pixel_drive(s, rows, w, d);
            } else {
                matvec<0>(g, outside, y, z);
                std::fill_n(d, g, 0.0);
            }
            for (int64_t c = 0; c < g; ++c) {
                u[static_cast<std::size_t>(c * P + packed)] = (z[c] + s.rate * y[c] + d[c]) * scale;
            }
        }
    }

    // out = r = b - A deviation[v] (one CPU application); returns |r|. Under `scratch`.
    double true_residual(int64_t v) {
        parallel_for(s.box_x, threads, CHECK_ROWS,
                     [this, v](int64_t x, int32_t) { transport_input(v, x); });
        const ak_context ctx{nullptr, AK_HOST, threads, AK_F64, 0.0};
        const ak_status status =
            cpu().apply(s.transport, &ctx, static_cast<int32_t>(v), u.data(), out.data(), nullptr);
        ++checks;
        if (status != AK_OK) {
            throw Failure{status};
        }
        const T* delta = deviation + v * vec.n;
        const int64_t n = vec.n;
        double *r = out.data(), *sums = partial.data();
        const double* input = u.data();
        parallel_for(static_cast<int64_t>(partial.size()), threads, 1,
                     [=](int64_t c, int32_t) { sums[c] = residual_chunk(r, input, delta, n, c); });
        double sum = 0.0;
        for (const double chunk : partial) { // in order: the same norm at any thread count
            sum += chunk;
        }
        return std::sqrt(sum);
    }

    // rhs = out / r_norm in float32.
    void narrow_residual(double r_norm, float* rhs) {
        const Start<double> r{{out.data()}, {1.0}, 1};
        form_start(r, 0, r_norm, rhs, vec.n, threads);
    }

    // Class v's start x0 into `deviation` and its r0 / |r0| into rhs; returns |r0|. A start whose
    // residual exceeds the reference is dropped for x0 = 0, as gmres_class does.
    double start_residual(const Start<T>& start, int64_t v, float* rhs) {
        T* x = deviation + v * vec.n;
        form_start(start, v, 1.0, x, vec.n, threads);
        std::lock_guard<std::mutex> hold(scratch);
        const double started = now_ms();
        double r_norm = true_residual(v);
        if (start.count > 0 && r_norm > reference[static_cast<std::size_t>(v)]) {
            form_start(Start<T>{}, v, 1.0, x, vec.n, threads);
            r_norm = true_residual(v);
        }
        narrow_residual(r_norm, rhs);
        start_ms += now_ms() - started;
        return r_norm;
    }

    // Class v's residual in float64; a class above the tolerance joins `failed`, else it is final.
    void check_on_host(int64_t v) {
        const auto at = static_cast<std::size_t>(v);
        std::lock_guard<std::mutex> hold(scratch);
        const double b = reference[at], r_norm = true_residual(v);
        const double relative =
            b > 0.0 ? r_norm / b : (r_norm == 0.0 ? 0.0 : INFINITY); // NaN fails
        residual[at] = relative;
        if (relative > tolerance && b > 0.0) {
            failed.push_back({v, std::vector<float>(static_cast<std::size_t>(vec.n)), r_norm});
            narrow_residual(r_norm, failed.back().rhs.data());
        } else {
            final[at] = 1;
        }
    }

    // A class: the widened solution (then marked so), its residual (r too when checked here), then
    // the chi of the classes that are final with every class before them.
    void check(const Solved& solved) {
        const double started = now_ms();
        const auto v = static_cast<std::size_t>(solved.v);
        widen(solved.delta, deviation + solved.v * vec.n, vec.n, threads, solved.add, solved.scale);
        convert_ms += now_ms() - started;
        {
            std::lock_guard<std::mutex> hold(lock);
            widened[v] = 1;
        }
        changed.notify_all();
        if (std::isnan(solved.bound)) {
            check_on_host(solved.v);
        } else {
            residual[v] = solved.bound; // accepted on the device
            final[v] = 1;
        }
        check_ms += now_ms() - started;
        chi.through(std::find(final.begin() + chi.read, final.end(), 0) - final.begin());
    }

    // The checker thread: every class as the lanes post it.
    void loop() {
        try {
            for (std::size_t next = 0; next < expected; ++next) {
                Solved solved{};
                {
                    std::unique_lock<std::mutex> hold(lock);
                    changed.wait(hold, [&] { return posted.size() > next || stop; });
                    if (stop) {
                        return;
                    }
                    solved = posted[next];
                }
                check(solved);
            }
        } catch (...) {
            std::lock_guard<std::mutex> hold(lock);
            error = std::current_exception();
            stop = true; // release the lanes
        }
        changed.notify_all();
    }

    void post(const Solved& solved) {
        {
            std::lock_guard<std::mutex> hold(lock);
            posted.push_back(solved);
        }
        changed.notify_all();
    }

    // A lane failed: the checker and the other lanes stop; the first error is kept.
    void abort(std::exception_ptr failure) {
        {
            std::lock_guard<std::mutex> hold(lock);
            error = error != nullptr ? error : failure;
            stop = true;
        }
        changed.notify_all();
    }

    // Waits until class `v` is widened (its slot is free); returns the ms waited.
    double wait_widened(int64_t v) {
        const double started = now_ms();
        std::unique_lock<std::mutex> hold(lock);
        changed.wait(hold, [&] { return widened[static_cast<std::size_t>(v)] != 0 || stop; });
        if (error != nullptr) {
            std::rethrow_exception(error);
        } else {
            return now_ms() - started;
        }
    }
};

// Runs the checker on its own thread and joins it on every exit.
template <typename T> class CheckThread {
  public:
    explicit CheckThread(Checker<T>& c) : c_(c), thread_(&Checker<T>::loop, &c) {}
    CheckThread(const CheckThread&) = delete;
    CheckThread& operator=(const CheckThread&) = delete;
    ~CheckThread() { join(); }
    void join() {
        if (thread_.joinable()) {
            {
                std::lock_guard<std::mutex> hold(c_.lock);
                c_.stop = c_.posted.size() < c_.expected; // unwinding: no class to wait for
            }
            c_.changed.notify_all();
            thread_.join();
        }
    }

  private:
    Checker<T>& c_;
    std::thread thread_;
};

// One lane: its classes solved in float32 on its Vectors, each started from the ones before it if
// `chained`, then posted to the checker thread (or checked here when not overlapped).
template <typename T> struct Lane {
    const MetalSlab& s;
    const ak_slab_problem& p;
    const Start<T>& start;
    Vectors& vec;
    Checker<T>& checker;
    std::vector<Task> tasks;
    Rhs rhs;
    bool chained;
    int32_t threads;
    bool overlap;
    float tau;
    double inner_scale; // float32 stopping tolerance over its aim
    bool accepts;       // on the float32 residual and its margin; else every class is checked
    Tally tally{};
    int64_t formed = 0;
    double exposed_ms = 0.0, convert_ms = 0.0, solve_ms = 0.0;
    double table_ms = 0.0; // its classes' references, inverses and float32 drive tables
};

// Class v's float32 drive table D_k / s into the lane's drive (s = device_scale of its reference).
template <typename T> void narrow_drive(Lane<T>& lane, int64_t v, double scale) {
    const MetalSlab& s = lane.s;
    const int64_t block = s.n_nodes * s.n_defect * s.n_ground;
    const double* table = lane.checker.table + v * block;
    float* drive = host<float>(lane.vec.drive) + v * block;
    for (int64_t i = 0; i < block; ++i) {
        drive[i] = static_cast<float>(table[i] / scale);
    }
}

// The class of `turn` of a DRIVE lane divided by its device_scale: its drive table and its start.
template <typename T> void prepare_drive(Lane<T>& lane, int64_t turn) {
    const int64_t v = lane.tasks[static_cast<std::size_t>(turn)].v;
    const double scale = device_scale(lane.checker.reference[static_cast<std::size_t>(v)]);
    narrow_drive(lane, v, scale);
    const double converting = now_ms();
    form_start(lane.start, v, scale, host<float>(lane.vec.start[turn % START_SLOTS]), lane.vec.n,
               lane.threads);
    lane.convert_ms += now_ms() - converting;
}

// The class of `turn`: its reference (Checker::reference_of), its pixel inverses and its right-hand
// side, into the lane's slots of the turn. Runs on the lane's thread for its first class, then on
// its own thread while the lane's previous class is on the device (whose drive rows and slots it
// does not touch).
template <typename T> void prepare_class(Lane<T>& lane, int64_t turn) {
    const double tabling = now_ms(), converted = lane.convert_ms;
    Task& task = lane.tasks[static_cast<std::size_t>(turn)];
    float* b = host<float>(lane.vec.b[turn % SLOTS]);
    prepare_inverses(lane.s, lane.vec, task.v, turn % SLOTS, lane.checker.tau,
                     turn > 0 ? std::min(lane.threads, AHEAD_THREADS) : lane.threads);
    double residual_ms = 0.0;
    switch (lane.rhs) {
    case Rhs::DRIVE:
        lane.checker.reference_of(task.v, lane.threads);
        prepare_drive(lane, turn);
        break;
    case Rhs::START: {
        lane.checker.reference_of(task.v, lane.threads);
        const double residual = now_ms();
        task.r_norm = lane.checker.start_residual(lane.start, task.v, b);
        residual_ms = now_ms() - residual;
        break;
    }
    case Rhs::FAILED:
        std::copy(task.rhs.begin(), task.rhs.end(), b);
        task.rhs = {};
        break;
    }
    lane.table_ms += now_ms() - tabling - residual_ms - (lane.convert_ms - converted);
}

// GMRES for the class of `turn` with the operations of `Ops` (DeviceClass or PipelinedClass), its
// reference relative to its device_scale; `last`: that of the class before.
template <class Ops, typename T> Solved solve_drive(Lane<T>& lane, int64_t turn, double& last) {
    const int64_t v = lane.tasks[static_cast<std::size_t>(turn)].v;
    const double unscaled = lane.checker.reference[static_cast<std::size_t>(v)];
    const double scale = device_scale(unscaled);
    const double reference = unscaled / scale; // in [1, 2), 0 or NaN
    const bool cold = lane.start.count == 0;
    const double aim = lane.p.tolerance - (lane.accepts ? DEVICE_MARGIN : 0.0);
    Ops ops(lane.s, lane.vec, lane.tally, v,
            Turn{turn, lane.chained, static_cast<float>(last / scale), cold}, true, lane.tau);
    const GmresResult result =
        gmres_class(ops, std::max(aim * lane.inner_scale, GMRES_FLOAT_FLOOR), reference,
                    lane.p.restart, lane.p.max_restarts, !cold || turn > 0);
    last = scale;
    lane.formed += result.formed ? 1 : 0;
    return {v, host<float>(lane.vec.delta[turn % SLOTS]), scale, false,
            device_bound(result.residual, reference, lane.accepts, lane.p.tolerance).value_or(NAN)};
}

// |x| of [n] floats, summed in float64 over NORM_SUMS interleaved sums, which vectorise.
double norm_of(const float* x, int64_t n) {
    std::array<double, NORM_SUMS> sums{};
    const int64_t whole = n - n % NORM_SUMS;
    for (int64_t at = 0; at < whole; at += NORM_SUMS) {
        for (int64_t k = 0; k < NORM_SUMS; ++k) {
            sums[static_cast<std::size_t>(k)] += static_cast<double>(x[at + k]) * x[at + k];
        }
    }
    double total = 0.0;
    for (int64_t at = whole; at < n; ++at) {
        total += static_cast<double>(x[at]) * x[at];
    }
    return std::sqrt(std::accumulate(sums.begin(), sums.end(), total));
}

// The correction of the class of `turn`: A M e = r / |r|, delta += |r| M e.
template <typename T> Solved solve_correction(Lane<T>& lane, int64_t turn) {
    const Task& task = lane.tasks[static_cast<std::size_t>(turn)];
    const double reference = lane.checker.reference[static_cast<std::size_t>(task.v)];
    const float* delta = host<float>(lane.vec.delta[turn % SLOTS]);
    DeviceClass ops(lane.s, lane.vec, lane.tally, task.v, Turn{turn}, false, lane.tau);
    if (task.r_norm <= lane.p.tolerance * reference) { // the start meets it
        ops.zero_delta();
        return {task.v, delta, 0.0, true, reference > 0.0 ? task.r_norm / reference : 0.0};
    }
    const double aim = CORRECTION_AIM * lane.p.tolerance * reference / task.r_norm -
                       (lane.accepts ? DEVICE_MARGIN : 0.0);
    const GmresResult result = gmres_class(ops, std::max(aim, GMRES_FLOAT_FLOOR), 1.0,
                                           lane.p.restart, lane.p.max_restarts, false); // |b| = 1
    const double bound = correction_bound(result.residual, norm_of(delta, lane.vec.n), task.r_norm,
                                          reference, lane.accepts, lane.p.tolerance)
                             .value_or(NAN);
    return {task.v, delta, task.r_norm, true, bound};
}

template <typename T> Solved solve_task(Lane<T>& lane, int64_t turn, double& last) {
    if (lane.rhs != Rhs::DRIVE) {
        return solve_correction(lane, turn);
    } else if (lane.accepts && lane.p.restart <= PIPELINED_RESTART) {
        return solve_drive<PipelinedClass>(lane, turn, last);
    } else {
        return solve_drive<DeviceClass>(lane, turn, last);
    }
}

// Runs a lane: its classes, each prepared during the one before it; an exception stops the
// checker and the other lanes (Checker::abort).
template <typename T> void run_lane(Lane<T>& lane) noexcept {
    try {
        std::future<void> next; // the lane's next class, prepared on its own thread
        *host<uint32_t>(lane.vec.order) = 0;
        double last = 1.0; // the last class's scale
        const auto count = static_cast<int64_t>(lane.tasks.size());
        for (int64_t turn = 0; turn < count; ++turn) {
            if (lane.overlap && turn >= SLOTS) {
                lane.exposed_ms +=
                    lane.checker.wait_widened(lane.tasks[static_cast<std::size_t>(turn - SLOTS)].v);
            }
            const double preparing = now_ms();
            if (next.valid()) {
                next.get();
            } else {
                prepare_class(lane, 0); // the lane's first class
            }
            if (lane.rhs == Rhs::START) { // it waits for a float64 residual
                lane.exposed_ms += now_ms() - preparing;
            }
            if (turn + 1 < count) {
                next = std::async(std::launch::async, prepare_class<T>, std::ref(lane), turn + 1);
            }
            const double solving = now_ms();
            const Solved solved = solve_task(lane, turn, last);
            lane.solve_ms += now_ms() - solving;
            if (lane.overlap) {
                lane.checker.post(solved);
            } else {
                lane.checker.check(solved);
            }
        }
    } catch (...) {
        lane.checker.abort(std::current_exception());
    }
}

// Lane `lane`'s Vectors, kept on the slab while the restart is unchanged.
Vectors& lane_vectors(MetalSlab& s, int32_t restart, int32_t lane) {
    make_lane(s, lane);
    std::shared_ptr<void>& kept = s.vectors[lane];
    if (kept == nullptr || static_cast<Vectors*>(kept.get())->stride != restart + 2) {
        kept = nullptr; // the old restart's memory first
        kept = std::make_shared<Vectors>(s, restart, lane);
    }
    Vectors& vec = *static_cast<Vectors*>(kept.get());
    // here, not in Vectors: ak_slab_set_tables may add nodes between two solves
    grow(s.device, vec.drive,
         static_cast<std::size_t>(s.n_velocity * s.n_nodes * s.n_defect * s.n_ground) *
             sizeof(float));
    return vec;
}

// The lanes of a class's vector length g P when the options leave them to the grid.
int32_t default_lanes(int64_t length, bool chained) {
    for (const GridLanes& rule : GRID_LANES) {
        if (length <= rule.length) {
            return rule.lanes;
        }
    }
    return chained ? LARGE_GRID_CHAINED_LANES : LARGE_GRID_LANES;
}

// The lanes of a solve: the options' (default_lanes when 0), at most one per class; 1 without
// overlap (inline checks share one scratch).
int32_t solve_lanes(const MetalSlab& s, const ak_metal_options& opt, bool chained) {
    const int32_t chosen =
        opt.lanes > 0 ? opt.lanes : default_lanes(s.n_ground * s.pixels, chained);
    return opt.overlap != 0 ? static_cast<int32_t>(std::min<int64_t>(chosen, s.n_velocity)) : 1;
}

// Runs the lanes (lane 0 on this thread) and, overlapped, the checker on its own; returns the ms
// waited for the checker after the lanes; rethrows the first failure.
template <typename T>
double run_lanes(std::vector<Lane<T>>& work, Checker<T>& checker, bool overlap) {
    std::optional<CheckThread<T>> thread;
    if (overlap) {
        thread.emplace(checker);
    }
    std::vector<std::thread> others;
    for (std::size_t lane = 1; lane < work.size(); ++lane) {
        others.emplace_back(run_lane<T>, std::ref(work[lane]));
    }
    run_lane(work[0]);
    for (std::thread& other : others) {
        other.join();
    }
    const double joining = now_ms();
    if (thread.has_value()) {
        thread->join();
    }
    if (checker.error != nullptr) {
        std::rethrow_exception(checker.error);
    } else {
        return now_ms() - joining; // every class solved and checked
    }
}

// The passes' tallies, summed over their lanes; host_ms over a pass's lanes is their mean,
// exposed_ms its longest lane wait (for a slot or a START residual) and the wait for its last
// check.
struct Totals {
    int32_t lanes = 0; // of the widest pass
    double gpu_ms = 0.0, host_ms = 0.0, exposed_ms = 0.0, convert_ms = 0.0, bytes = 0.0;
    double table_ms = 0.0;
    int64_t trips = DWELL_TRIPS, calls = 0, moved = 0, formed = 0;
};

template <typename T> void add_pass(Totals& t, std::vector<Lane<T>>& work, double waited_ms) {
    double exposed_ms = 0.0, bytes = 0.0;
    for (Lane<T>& lane : work) {
        harvest(lane.tally);
        exposed_ms = std::max(exposed_ms, lane.exposed_ms);
        bytes += lane.vec.bytes();
        t.formed += lane.formed;
        t.convert_ms += lane.convert_ms;
        t.table_ms += lane.table_ms;
        t.gpu_ms += lane.tally.gpu_ms;
        t.host_ms +=
            std::max(0.0, lane.solve_ms - lane.tally.gpu_ms) / static_cast<double>(work.size());
        t.trips += lane.tally.trips;
        t.calls += lane.tally.calls;
        t.moved += lane.tally.moved;
    }
    t.lanes = std::max(t.lanes, static_cast<int32_t>(work.size()));
    t.bytes = std::max(t.bytes, bytes);
    t.exposed_ms += exposed_ms + waited_ms;
}

// Shared-storage bytes of the slab's own buffers, the boxes of the `lanes` lanes included.
double slab_buffer_bytes(const MetalSlab& s, int32_t lanes) {
    double bytes = 0.0;
    for (const Buffer* buffer :
         {&s.packed_of, &s.multiplier32, &s.generator32, &s.outside32, &s.inverse32,
          &s.inverse_outside32, &s.node_index, &s.node_weight, &s.defect_weight, &s.pixel_order}) {
        bytes += static_cast<double>(buffer->get()->length());
    }
    if (s.lit != nullptr) {
        for (const Buffer* buffer : {&s.lit->spans, &s.lit->row_roots, &s.lit->column_roots}) {
            bytes += static_cast<double>(buffer->get()->length());
        }
    }
    for (int32_t lane = 0; lane < lanes; ++lane) {
        bytes += static_cast<double>(s.box[lane].get()->length());
    }
    return bytes;
}

// The class of the largest residual: the first of them, a NaN ranking above every number.
int64_t worst_class(const std::vector<double>& residual) {
    const auto top = std::max_element(residual.begin(), residual.end(), [](double a, double b) {
        return !std::isnan(a) && (std::isnan(b) || a < b);
    });
    return top - residual.begin();
}

// tau of the intensity: radial_dwell_time on a radial slab, else dwell_time.
double slab_dwell_time(const MetalSlab& s, const double* intensity, int32_t threads) {
    return s.radial != nullptr ? radial_dwell_time(s, intensity, threads)
                               : dwell_time(s, intensity);
}

// The radial solve (radial.h) after the setup of solve: the start in float32, every class on the
// device and checked in float64 on the host, chi on the host; the report and stats as solve's.
template <typename T>
void solve_radial(MetalSlab& s, const ak_slab_problem& p, const Start<T>& start,
                  const double* table, int32_t threads, double started, T* deviation, double* chi,
                  ak_slab_report& report) {
    const int64_t n = s.n_ground * s.pixels;
    float* y = radial_start(s, p.restart);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        form_start(start, v, 1.0, y + v * n, n, threads); // radial_solve scales it
    }
    const double setup_ms = now_ms() - started;
    const RadialResult r =
        radial_solve(s, p, table, report.tau, start.count > 0, threads, deviation);
    const double solved = now_ms();
    ChiSum<T> sum(s, p, deviation, chi, threads);
    sum.through(s.n_velocity);
    report.stage_ms[STAGE_READOUT] = now_ms() - solved;
    const int64_t worst = worst_class(r.residual);
    report.residual = r.residual[static_cast<std::size_t>(worst)];
    report.operator_calls = r.calls;
    report.stage_ms[STAGE_GPU] = r.gpu_ms;
    report.stage_ms[STAGE_CHECK] = r.check_ms;
    report.stage_ms[STAGE_SETUP] = setup_ms + r.drive_ms + r.block_ms;
    s.stats = {};
    s.stats.round_trips = r.trips;
    s.stats.checks = r.checks;
    s.stats.refinements = r.refinements;
    s.stats.gpu_ms = r.gpu_ms;
    s.stats.check_ms = r.check_ms;
    s.stats.wall_ms = now_ms() - started;
    s.stats.worst_class = worst;
}

// What a solve's first pass solves for: the correction of a float64 state's start when the
// tolerance is out of the device margin's reach (the float32 solution of the drive would fail its
// check), else the drive.
template <typename T>
Rhs first_rhs(const ak_metal_options& opt, const Start<T>& start, double tolerance) {
    const bool correct = std::is_same_v<T, double> && start.count > 0 && opt.host_check == 0 &&
                         tolerance <= DEVICE_MARGIN;
    return correct ? Rhs::START : Rhs::DRIVE;
}

// One pass over the lanes: every task solved, then accepted or checked (the misses to
// checker.failed).
template <typename T>
void run_pass(MetalSlab& s, const ak_metal_options& opt, const ak_slab_problem& p,
              const Start<T>& start, Checker<T>& checker, std::vector<Task> tasks, Rhs rhs,
              int32_t threads, Totals& totals) {
    const double started = now_ms();
    const bool overlap = opt.overlap != 0, drive = rhs == Rhs::DRIVE;
    const bool chained = drive && start.count < EXTRAPOLATED_TERMS;
    const auto count = static_cast<int64_t>(tasks.size());
    const auto lanes = static_cast<int32_t>(std::min<int64_t>(solve_lanes(s, opt, chained), count));
    // a correction is added in float64: a float32 state, which rounds it, is checked as stored
    const bool accepts =
        opt.host_check == 0 && (drive ? p.tolerance > DEVICE_MARGIN : std::is_same_v<T, double>);
    checker.expect(tasks.size());
    std::vector<Lane<T>> work;
    for (int32_t lane = 0; lane < lanes; ++lane) {
        work.push_back({s,
                        p,
                        start,
                        lane_vectors(s, p.restart, lane),
                        checker,
                        {},
                        rhs,
                        chained,
                        threads,
                        overlap,
                        static_cast<float>(checker.tau),
                        opt.inner_scale,
                        accepts});
    }
    for (int64_t i = 0; i < count; ++i) {
        // consecutive classes to a chained lane, as neighbours start each other best; else in turn
        const int64_t lane = chained ? ((i + 1) * lanes - 1) / count : i % lanes;
        work[static_cast<std::size_t>(lane)].tasks.push_back(
            std::move(tasks[static_cast<std::size_t>(i)]));
    }
    totals.table_ms += now_ms() - started; // new lanes' vectors
    const double waited_ms = run_lanes(work, checker, overlap);
    add_pass(totals, work, waited_ms);
}

// The first pass over every class (or the radial solve), then the correction passes over the
// classes that failed their check, chi summed behind them; the slab's lock is held. T: the state's
// float or double (ctx.precision AK_F32 or AK_F64).
template <typename T>
void solve(MetalSlab& s, const ak_context& ctx, const ak_slab_problem& p, const Start<T>& start,
           T* deviation, double* chi, ak_slab_report& report) {
    const double started = now_ms();
    const ak_status listed = check_listed(s, p.intensity, s.window_x * s.window_y);
    if (listed != AK_OK) {
        throw Failure{listed};
    }
    const ak_metal_options opt = options();
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    const int32_t check_threads = opt.check_threads > 0 ? opt.check_threads : threads;
    const std::vector<double>& table = slab_drives(s, p.thermal);
    if (four_nodes(s)) { // tau of the drive map: it needs the lookup first
        lookup_nodes(s, p.intensity, threads);
        report.tau = slab_dwell_time(s, drive_strength(s, table.data(), threads).data(), threads);
        finish_prepare(s, report.tau, threads);
    } else {
        report.tau = slab_dwell_time(s, p.intensity, threads);
        prepare(s, ctx, report.tau, p.intensity);
    }
    if (s.radial != nullptr) {
        if (opt.host_check != 0) {
            throw Failure{AK_E_SHAPE};
        }
        return solve_radial(s, p, start, table.data(), threads, started, deviation, chi, report);
    }
    ChiSum<T> sum(s, p, deviation, chi, threads);
    Checker<T> checker(s, lane_vectors(s, p.restart, 0), table.data(), deviation, p.tolerance,
                       check_threads, report.tau, sum);
    std::vector<Task> tasks;
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        tasks.push_back({v});
    }
    const double setup_ms = now_ms() - started;
    Totals t;
    run_pass(s, opt, p, start, checker, std::move(tasks), first_rhs(opt, start, p.tolerance),
             threads, t);
    int64_t refinements = 0;
    for (int pass = 0; pass < AK_METAL_REFINEMENTS && !checker.failed.empty(); ++pass) {
        std::vector<Task> failed = std::exchange(checker.failed, {});
        refinements += std::ssize(failed);
        run_pass(s, opt, p, start, checker, std::move(failed), Rhs::FAILED, threads, t);
    }
    const double check_ms = checker.check_ms + checker.start_ms;
    const double convert_ms = checker.convert_ms + t.convert_ms;
    const int64_t worst = worst_class(checker.residual);
    report.residual = checker.residual[static_cast<std::size_t>(worst)];
    const double reading = now_ms();
    sum.through(s.n_velocity);
    report.stage_ms[STAGE_READOUT] = now_ms() - reading;
    report.formed_classes = t.formed;
    report.operator_calls = t.calls;
    report.sweep_bytes = t.moved * checker.vec.n * static_cast<int64_t>(sizeof(float));
    report.stage_ms[STAGE_GPU] = t.gpu_ms;
    report.stage_ms[STAGE_HOST] = t.host_ms;
    report.stage_ms[STAGE_CHECK] = check_ms;
    report.stage_ms[STAGE_EXPOSED] = t.exposed_ms;
    report.stage_ms[STAGE_SETUP] = setup_ms + t.table_ms + t.convert_ms;
    const double device_mb = (t.bytes + slab_buffer_bytes(s, t.lanes)) / BYTES_PER_MB;
    s.stats = {t.trips,      checker.checks, refinements,        t.gpu_ms,  check_ms,
               t.exposed_ms, convert_ms,     now_ms() - started, device_mb, worst};
}

// The Start of the state's T of `count` terms (T arrays behind the ABI's double pointers).
template <typename T>
Start<T> start_of(const double* const* terms, const double* coefficients, int32_t count) {
    Start<T> start;
    start.count = count;
    for (int32_t k = 0; k < count; ++k) {
        start.terms[static_cast<std::size_t>(k)] = reinterpret_cast<const T*>(terms[k]);
        start.coefficients[static_cast<std::size_t>(k)] = coefficients[k];
    }
    return start;
}

// solve with the state's T of ctx.precision (AK_F32: float, else double).
void solve_state(MetalSlab& s, const ak_context& ctx, const ak_slab_problem& p,
                 const double* const* terms, const double* coefficients, int32_t count,
                 double* deviation, double* chi, ak_slab_report& report) {
    if (ctx.precision == AK_F32) {
        solve(s, ctx, p, start_of<float>(terms, coefficients, count),
              reinterpret_cast<float*>(deviation), chi, report);
    } else {
        solve(s, ctx, p, start_of<double>(terms, coefficients, count), deviation, chi, report);
    }
}

// ak_metal_slab_solve_from's checks of its terms (AK_E_ARG, AK_E_ALIGN as ak_slab_solve's).
ak_status check_terms(const ak_slab_problem* problem, const double* const* terms,
                      const double* coefficients, int32_t count, const double* deviation,
                      const double* chi, const ak_slab_report* report) {
    if (terms == nullptr || coefficients == nullptr || count < 1 || count > AK_COMBINE_MAX_TERMS) {
        return AK_E_ARG;
    }
    for (int32_t k = 0; k < count; ++k) {
        const ak_status checked = terms[k] == nullptr
                                      ? AK_E_ARG
                                      : check_problem(problem, terms[k], deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
    }
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_metal_configure(const ak_metal_options* options) {
    if (options == nullptr) {
        return AK_E_ARG;
    } else if (!(options->inner_scale >= 1.0) || options->check_threads < 0 || options->lanes < 0 ||
               options->lanes > AK_METAL_LANES ||
               (options->host_check != 0 && options->host_check != 1)) {
        return AK_E_SHAPE;
    } else {
        std::lock_guard<std::mutex> lock(g_options_lock);
        g_options = *options;
        return AK_OK;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_solve(ak_slab slab, const ak_context* ctx,
                                             const ak_slab_problem* problem, const double* initial,
                                             double* deviation, double* chi,
                                             ak_slab_report* report) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_state_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_problem(problem, initial, deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
        *report = ak_slab_report{};
        std::lock_guard<std::mutex> hold(found->busy);
        const double one = 1.0;
        solve_state(*found, *ctx, *problem, &initial, &one, initial != nullptr ? 1 : 0, deviation,
                    chi, *report);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_metal_slab_solve_from(ak_slab slab, const ak_context* ctx,
                                                        const ak_slab_problem* problem,
                                                        const double* const* terms,
                                                        const double* coefficients, int32_t count,
                                                        double* deviation, double* chi,
                                                        ak_slab_report* report) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_state_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked =
            check_terms(problem, terms, coefficients, count, deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
        *report = ak_slab_report{};
        std::lock_guard<std::mutex> hold(found->busy);
        solve_state(*found, *ctx, *problem, terms, coefficients, count, deviation, chi, *report);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_solve_device(ak_slab slab, const ak_context* ctx,
                                                    const ak_slab_problem* problem,
                                                    const ak_metal_buffer* initial,
                                                    ak_metal_buffer* deviation,
                                                    ak_metal_buffer* chi, ak_slab_report* report) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_state_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        if (found->radial != nullptr) {
            return AK_E_SHAPE; // plane slabs only
        }
        if (problem == nullptr || problem->intensity == nullptr) {
            return AK_E_ARG;
        }
        const std::size_t intensity_need = static_cast<std::size_t>(
            intensity_axes(*found) * found->window_x * found->window_y * sizeof(double));
        HeldBuffers helds; // released on every exit, including a throw from solve_state
        ak_status checked = check_metal_contents(problem->intensity, found->device, intensity_need,
                                                 &helds.intensity);
        if (checked != AK_OK) {
            return checked;
        }
        const std::size_t state_need =
            static_cast<std::size_t>(found->n_velocity * found->n_ground * found->pixels *
                                     (ctx->precision == AK_F32 ? sizeof(float) : sizeof(double)));
        const std::size_t chi_need =
            static_cast<std::size_t>(std::max<int32_t>(problem->n_readouts, 0) * found->window_x *
                                     found->window_y * AK_COMPLEX_PARTS * sizeof(double));
        void *initial_ptr = nullptr, *deviation_ptr = nullptr, *chi_ptr = nullptr;
        if (initial != nullptr) {
            checked = check_metal_buffer(initial->buffer, found->device, state_need, &initial_ptr,
                                         &helds.initial);
        }
        if (checked == AK_OK && deviation != nullptr) {
            checked = check_metal_buffer(deviation->buffer, found->device, state_need,
                                         &deviation_ptr, &helds.deviation);
        }
        if (checked == AK_OK && chi != nullptr) {
            checked =
                check_metal_buffer(chi->buffer, found->device, chi_need, &chi_ptr, &helds.chi);
        }
        if (checked != AK_OK || deviation == nullptr || chi == nullptr) {
            return checked == AK_OK ? AK_E_ARG : checked;
        }
        checked = check_problem(problem, static_cast<const double*>(initial_ptr),
                                static_cast<double*>(deviation_ptr), static_cast<double*>(chi_ptr),
                                report);
        if (checked != AK_OK) {
            return checked;
        }
        *report = ak_slab_report{};
        const double one = 1.0;
        const double* initial_term = static_cast<const double*>(initial_ptr);
        const double* const* terms = &initial_term;
        std::lock_guard<std::mutex> hold(found->busy);
        solve_state(*found, *ctx, *problem, terms, &one, initial != nullptr ? 1 : 0,
                    static_cast<double*>(deviation_ptr), static_cast<double*>(chi_ptr), *report);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
