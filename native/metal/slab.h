#ifndef ALKALICHI_METAL_SLAB_H
#define ALKALICHI_METAL_SLAB_H

#include <Metal/Metal.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "alkalichi/metal.h"
#include "slab_pixel.h"
#include "slab_tables.h"

// State of one tier-2 plane slab on the Apple GPU (ak_slab_* of alkalichi/metal.h): the shared
// host tables (native/cpu/slab_tables.h), their float32 copies in shared-storage buffers, the box
// [ceil(g / 2)][Bx][By] of complex numbers convolved in place, component c the real (c even) or
// imaginary part of field c / 2, read and written on the mask alone, and the float64 CPU slab that
// certifies a solve (native/metal/solve.cpp): `transport`, rate -lambda (lambda = transport_scale,
// the power of 2 nearest the medium's rate, 1 for rate 0), S = S0 = 0, prepared with tau = 0, so
// that its operator is u -> u + m G * (lambda u): one application gives b - A delta.
// slab.cpp is the only translation unit that includes vkFFT.h (it holds metal-cpp's
// implementation); the others see the transform through encode_transform.

constexpr uint32_t PIXEL_GROUP = 256;   // threads of a pixel kernel group
constexpr uint32_t SWEEP_THREADS = 256; // threads of a sweep group (defined for slab.metal too)
constexpr uint32_t SIMD_WIDTH =
    32; // threads of a SIMD group on Apple GPUs (defined for slab.metal too)
constexpr uint32_t SWEEP_CHUNK =
    8192;                        // entries of one float32 partial sum (defined for slab.metal)
constexpr int32_t DOT_BLOCK = 8; // vectors per dots dispatch: slab.metal's dots_1 .. dots_8
// counts with a slab.metal arnoldi instance (arnoldi_1 .. arnoldi_16): at least the restart of a
// pipelined solve (solve.cpp PIPELINED_RESTART)
constexpr int32_t ARNOLDI_DOTS = 16;

// Milliseconds on the steady clock, for the stage timings.
inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// A failed Metal or VkFFT call, or a failed CPU slab call: its status.
struct Failure {
    ak_status status;
};

// Retains a metal-cpp object (newBuffer, newLibrary, ...) and releases it with its owner.
template <class T> struct Owned {
    T* p = nullptr;
    Owned() = default;
    explicit Owned(T* q) : p(q) {}
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    Owned(Owned&& o) noexcept : p(o.p) { o.p = nullptr; }
    Owned& operator=(Owned&& o) noexcept {
        std::swap(p, o.p);
        return *this;
    }
    ~Owned() {
        if (p != nullptr) {
            p->release();
        }
    }
    T* get() const { return p; }
};
using Buffer = Owned<MTL::Buffer>;

// Retained references from check_metal_buffer / check_metal_contents, released on scope exit
// (including when a solve or readout throws). The checks leave a field null on failure.
struct HeldBuffers {
    MTL::Buffer *intensity = nullptr, *initial = nullptr, *deviation = nullptr, *chi = nullptr;
    HeldBuffers() = default;
    HeldBuffers(const HeldBuffers&) = delete;
    HeldBuffers& operator=(const HeldBuffers&) = delete;
    ~HeldBuffers() {
        for (MTL::Buffer* buffer : {intensity, initial, deviation, chi}) {
            if (buffer != nullptr) {
                buffer->release();
            }
        }
    }
};

// Every kernel of slab.metal compiled for one ground-state count (the "#define G" prefix).
struct Kernels {
    Owned<MTL::ComputePipelineState> pump, precondition, drain, clear_outside, multiply, drive,
        warm, intensity, dwell, coefficients, start_scale, advance_start, next_order, update, fill,
        copy, fine_rows, fine_chi, fine_chi_corners;
    Owned<MTL::ComputePipelineState> dots[DOT_BLOCK];       // dots_1 .. dots_8
    Owned<MTL::ComputePipelineState> arnoldi[ARNOLDI_DOTS]; // arnoldi_1 .. arnoldi_16
    Owned<MTL::ComputePipelineState> radial_pixels, radial_block, radial_gemm, radial_arnoldi,
        radial_update, radial_residual; // radial.metal
};

// The kernels' geometry argument (slab.metal Geo), by value through setBytes.
struct Geo {
    uint32_t box_x, box_y;
    uint32_t window_x, window_y, offset_x, offset_y;
    uint32_t pixels, n_nodes, velocity;
    float rate;
    uint32_t n_defect;
    uint32_t n_base;    // 0 unless AK_DEFECT_WEIGHTS
    uint32_t listed;    // 1: AK_DEFECT_LISTED
    uint32_t exact = 0; // 1: some pixels take their own M (DeviceInverses)
};

struct LitConvolution; // the pruned convolution of the box (lit_fft.h)
struct Transform;      // a VkFFT application on the box (slab.cpp)
struct Radial;         // a radial slab's HODLR operator and solve buffers (radial.cpp)

struct MetalSlab : SlabTables {
    MTL::Device* device = nullptr;      // the process's (gpu() in slab.cpp)
    MTL::CommandQueue* queue = nullptr; // the process's
    std::shared_ptr<const Kernels> kernels;
    Buffer packed_of; // [Bx][By] int packed index of a box pixel, -1 off the mask
    std::unique_ptr<LitConvolution> lit; // null: VkFFT transforms the box
    // float multiplier times 1 / (Bx By): in the order of `lit` (lit_weight), else [Bx][By]
    Buffer multiplier32;
    Buffer generator32, outside32;       // float copies of the SlabTables arrays
    Buffer inverse32, inverse_outside32; // float (1 - tau S_k)^-1 and (1 - tau S0)^-1, by prepare
    Buffer node_index;                   // [Wx][Wy] int, or [Wx][Wy][4] listed, set by prepare
    Buffer node_weight;                  // [Wx][Wy] float, set by prepare; not of listed nodes
    // [Wx][Wy] float u of two axes, [2K][Wx][Wy] the term weights of AK_DEFECT_WEIGHTS, or
    // [Wx][Wy][4] the weights of listed nodes, set by prepare
    Buffer defect_weight;
    // [P] int box index x By + j of the mask pixel a pixel-kernel thread takes, in tiles of the box
    // (tiled_pixels); each prepare sorts every group's by node, so that a SIMD group's lanes read
    // the same table blocks
    Buffer pixel_order;
    // per lane: [ceil(g / 2)][Bx][By] float2; lane 0's made with the slab, another's by make_lane
    // before its first solve, then kept
    Buffer box[AK_METAL_LANES];
    std::unique_ptr<Transform> fft[AK_METAL_LANES]; // per lane, on its box; null with `lit`
    // the float64 interpolation of the last prepare, laid out as node_index and defect_weight
    std::vector<int32_t> host_index;
    std::vector<double> host_weight;
    std::vector<double> host_defect_weight;        // as defect_weight; empty with one axis
    ak_slab transport = -1;                        // CPU slab (ak_metal_set_cpu)
    double transport_scale = 1.0;                  // its lambda, s^-1
    ak_metal_stats stats{};                        // of the last solve
    std::shared_ptr<void> vectors[AK_METAL_LANES]; // solve.cpp's Vectors per lane, kept
    std::shared_ptr<void> fine;                    // fine.cpp's FineBuffers, kept
    // a slab with a convolution (radial.h): solved by radial.cpp, without box, lanes or transport
    std::shared_ptr<Radial> radial;
    std::mutex busy; // serialises the solves, fine readouts and stats reads of this slab
    MetalSlab() = default;
    MetalSlab(const MetalSlab&) = delete;
    MetalSlab& operator=(const MetalSlab&) = delete;
    ~MetalSlab();
};

// The pixel inverses (slab_tables.h PixelInverses) of one or more classes in float32, where the
// kernels read them. Buffers grow and are never shrunk; the slots are set only if count > 0.
struct DeviceInverses {
    Buffer slot;   // [classes][Wx][Wy] int, the pixel's block, -1: M interpolates the node inverses
    Buffer blocks; // [count][g][g] float column-major, every class's
    int64_t count = 0; // 0: every pixel of every class interpolates
    explicit DeviceInverses(MTL::Device* device);
    double bytes() const;
};

// One command buffer with one serial compute encoder, in its own autorelease pool.
class Batch {
  public:
    explicit Batch(const MetalSlab& s);
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    ~Batch();
    MTL::ComputeCommandEncoder* encoder() const { return encoder_; }
    MTL::CommandBuffer* buffer() const { return buffer_; }
    // Ends the encoding, commits and waits; returns the GPU ms. Throws Failure(AK_E_DEVICE) if the
    // command buffer failed.
    double run();
    // Ends the encoding, commits with `event` signalled to `value` after the work, and spins until
    // the event shows it (sooner than waitUntilCompleted); returns the command buffer, whose GPU ms
    // gpu_ms reads later. The caller reads shared buffers at the signal, before Completed: our
    // inference from encodeSignalEvent's documentation, not a guarantee (chi bitwise unchanged).
    // `value` exceeds every earlier one of `event`, which no other thread signals meanwhile.
    // Throws Failure(AK_E_DEVICE) if the command buffer failed.
    Owned<MTL::CommandBuffer> run(MTL::SharedEvent* event, uint64_t value);

  private:
    NS::AutoreleasePool* pool_;
    MTL::CommandBuffer* buffer_;
    MTL::ComputeCommandEncoder* encoder_;
    bool ended_ = false;
};

// Waits until a committed command buffer completes; returns its GPU ms. Throws
// Failure(AK_E_DEVICE) if it failed.
double gpu_ms(MTL::CommandBuffer* buffer);

// Shared by the translation units; defined in slab.cpp.
// `source` compiled with fast math off (the float32 error budget of 2026-12-03-metal-kernels.md
// assumes IEEE division and no reassociation), and one of its kernels. Throw Failure(AK_E_PLAN).
Owned<MTL::Library> compile_library(MTL::Device* device, const std::string& source);
MTL::ComputePipelineState* pipeline(MTL::Device* device, MTL::Library* library, const char* name);
std::shared_ptr<MetalSlab> find_slab(ak_slab id);
// The contents of a created buffer of the device and storageMode Shared, of at least `need` bytes
// and BUFFER_ALIGNMENT-aligned: AK_E_ARG for an unknown handle or one too small, AK_E_DEVICE for
// another device or storage mode, AK_E_ALIGN off the alignment. On AK_OK *held is a retained
// reference to the buffer (release it when done); on any other status *held is untouched.
ak_status check_metal_buffer(void* handle, MTL::Device* device, std::size_t need, void** contents,
                             MTL::Buffer** held);
// As check_metal_buffer, finding the buffer by its contents pointer (problem->intensity /
// fine->intensity of the device calls: the caller passes ak_metal_buffer_ptr's result).
ak_status check_metal_contents(const void* p, MTL::Device* device, std::size_t need,
                               MTL::Buffer** held);
// ctx non-null (else AK_E_ARG), precision AK_F64 or AK_F32 (the state's: ak_slab_solve,
// ak_slab_fine_chi; else AK_E_SHAPE), memory AK_HOST (else AK_E_DEVICE).
ak_status check_state_context(const ak_context* ctx);
// The CPU library's slab entry points (ak_metal_set_cpu); throws Failure(AK_E_PLAN) if unset.
const ak_metal_cpu& cpu();
// A shared-storage buffer of `bytes` (at least 16), zeroed; throws Failure(AK_E_MEMORY).
Buffer shared_buffer(MTL::Device* device, std::size_t bytes);
// `b` replaced by a shared_buffer of `bytes` if it is smaller; its contents are then lost.
void grow(MTL::Device* device, Buffer& b, std::size_t bytes);
template <class T> T* host(const Buffer& b) { return static_cast<T*>(b.get()->contents()); }
// Complex fields of the box: two components each.
inline int64_t box_fields(const SlabTables& s) {
    return (s.n_ground + AK_COMPLEX_PARTS - 1) / AK_COMPLEX_PARTS;
}
Geo geometry(const MetalSlab& s, int64_t v);
// With the class's pixel inverses, which the kernel then reads if there are any.
Geo geometry(const MetalSlab& s, int64_t v, const DeviceInverses& inverses);
// The window's interpolation (float64 on the host, float on the device) from the intensity
// [axes][Wx][Wy] (node_lookup on each axis, node index i n_defect + k; listed: read_listed).
void lookup_nodes(MetalSlab& s, const double* intensity, int32_t threads);
// The node inverses at tau after lookup_nodes (invert_window), their float copies and the cells of
// a slab of four nodes a pixel.
void finish_prepare(MetalSlab& s, double tau, int32_t threads);
// Class v's pixel inverses in float64 (invert_pixels) after finish_prepare at the same tau; count 0
// unless four_nodes.
void pixel_inverses(const MetalSlab& s, int64_t v, double tau, int32_t threads, PixelInverses& out);
// The pixel inverses of `classes` rounded to float32, one after the other; no command buffer in
// flight may read `out`.
void store_inverses(const MetalSlab& s, std::span<const PixelInverses> classes, int32_t threads,
                    DeviceInverses& out);
// lookup_nodes and finish_prepare on ctx.n_threads.
void prepare(MetalSlab& s, const ak_context& ctx, double tau, const double* intensity);
// The lane's box and its transform, unless made already. Throws Failure (AK_E_MEMORY, AK_E_PLAN).
void make_lane(MetalSlab& s, int32_t lane);
// The lane's box convolved with the multiplier, on the encoder: read and written on the mask alone,
// its other values lost.
void encode_transform(Batch& batch, const MetalSlab& s, int32_t lane);
// Dispatches the pixel kernel `pipe`, one thread per mask pixel.
void dispatch_pixels(Batch& batch, const MetalSlab& s, MTL::ComputePipelineState* pipe);
// out = A M (scale y) of class v on the lane's box; x = M (scale y) into `stored`; `exact`: the
// class's pixel inverses. Offsets are in bytes.
void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                     MTL::Buffer* y, std::size_t y_at, float scale, MTL::Buffer* stored,
                     std::size_t stored_at, MTL::Buffer* out, std::size_t out_at, int32_t lane);
// As above, with the float scale read at `scale_at` of `scale` when the operator runs (an earlier
// dispatch of the batch may write it).
void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                     MTL::Buffer* y, std::size_t y_at, MTL::Buffer* scale, std::size_t scale_at,
                     MTL::Buffer* stored, std::size_t stored_at, MTL::Buffer* out,
                     std::size_t out_at, int32_t lane);
// delta = M y of class v.
void encode_precondition(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                         MTL::Buffer* y, MTL::Buffer* delta, std::size_t delta_at);
// out = in rounded to float32, on `threads` pool threads (defined in solve.cpp).
void narrow(const double* in, float* out, int64_t n, int32_t threads);
// out = scale * in, or out += scale in (summed in float64, rounded to T) if `add`, on `threads`
// pool threads; T float or double (defined in solve.cpp).
template <typename T>
void widen(const float* in, T* out, int64_t n, int32_t threads, bool add, double scale);
// The four nodes of window pixel w of a slab of four_nodes on a class table of `size`
// entries per node (slab_pixel.h Corners), after lookup_nodes (defined in solve.cpp).
Corners<double> corners(const MetalSlab& s, const double* table, int64_t size, std::size_t w);
// The first n terms of window pixel w of a slab of AK_DEFECT_WEIGHTS on a class table of `size`
// entries per node and term (slab_pixel.h Weighted; native/cpu/slab_operator.cpp pixel_terms),
// after lookup_nodes (defined in solve.cpp).
Weighted<double> weighted(const MetalSlab& s, const double* table, int64_t size, std::size_t w,
                          int64_t n);
// d = m (S - S0) p_th of window pixel w of the class whose drive_table rows are at `table`
// (slab_pixel.h drive on one or two axes or the K terms; defined in solve.cpp).
void pixel_drive(const MetalSlab& s, const double* table, std::size_t w, double* d);
// tau = <I, G * I> / <I, I> on the window and the mask (float32 sums per chunk, float64 over the
// chunks), 0 for I = 0; one round trip on lane 0.
double dwell_time(const MetalSlab& s, const double* intensity);

#endif // ALKALICHI_METAL_SLAB_H
