// Tier-2 plane slab operator on the Apple GPU (ak_slab_create and _destroy of alkalichi/metal.h):
// the device, the kernels, the registry, the float32 tables, and the VkFFT transforms of a box that
// lit_fft.h does not plan. The only translation unit that includes vkFFT.h, which holds metal-cpp's
// implementation (NS_PRIVATE_IMPLEMENTATION and the like). vkFFT.h first: it defines the metal-cpp
// implementation macros before Metal.hpp is included.
#include <vkFFT.h>

#include "slab.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <thread>

#include "class_starts.h"
#include "export.h"
#include "kernels_source.h"
#include "lit_fft.h"
#include "pool.h"
#include "radial.h"
#include "radial_control.h"
#include "slab_fine.h"
#include "slab_pixel.h"
#include "slab_registry.h"

Owned<MTL::Library> compile_library(MTL::Device* device, const std::string& source) {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    options->setFastMathEnabled(false);
    NS::Error* error = nullptr;
    Owned<MTL::Library> library(device->newLibrary(
        NS::String::string(source.c_str(), NS::UTF8StringEncoding), options, &error));
    options->release();
    pool->release();
    if (library.get() == nullptr) {
        throw Failure{AK_E_PLAN};
    } else {
        return library;
    }
}

MTL::ComputePipelineState* pipeline(MTL::Device* device, MTL::Library* library, const char* name) {
    MTL::Function* function =
        library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
    if (function == nullptr) {
        throw Failure{AK_E_PLAN};
    }
    NS::Error* error = nullptr;
    MTL::ComputePipelineState* made = device->newComputePipelineState(function, &error);
    function->release();
    if (made == nullptr) {
        throw Failure{AK_E_PLAN};
    } else {
        return made;
    }
}

namespace {

constexpr int FFT_FORWARD = -1, FFT_INVERSE = 1; // VkFFTAppend directions
constexpr int64_t LOOKUP_ROWS = 16;              // window rows per pool chunk of the node lookup
constexpr int64_t NARROW_NODES = 64;          // g x g inverses per pool chunk of their float32 copy
constexpr std::size_t MIN_BUFFER_BYTES = 16;  // least bytes of a buffer: none is made empty
constexpr std::size_t BUFFER_ALIGNMENT = 256; // bytes: ak_metal_buffer_create rounds up to this
constexpr int64_t TILE_X = 8, TILE_Y = 32;    // box rows and columns of a tile of pixel_order
constexpr int64_t ORDER_GROUPS = 16;          // pixel groups per pool chunk of their sort

SlabRegistry<MetalSlab> g_slabs;
std::mutex g_cpu_lock;
ak_metal_cpu g_cpu{};
bool g_cpu_set = false;

// The process's Metal device and queue, made on first use; null device without Metal.
struct Gpu {
    MTL::Device* device = nullptr;
    MTL::CommandQueue* queue = nullptr;
    Gpu() {
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        device = MTL::CreateSystemDefaultDevice();
        queue = device != nullptr ? device->newCommandQueue() : nullptr;
        pool->release();
    }
};

const Gpu& gpu() {
    static const Gpu instance;
    return instance;
}

// The defines slab.metal takes from the host: its one definition of each value is slab.h's,
// class_starts.h's, slab_fine.h's or radial_control.h's.
std::string kernel_prelude(int64_t g) {
    return "#define G " + std::to_string(g) + "\n#define SWEEP_THREADS " +
           std::to_string(SWEEP_THREADS) + "u\n#define SIMD " + std::to_string(SIMD_WIDTH) +
           "u\n#define SWEEP_CHUNK " + std::to_string(SWEEP_CHUNK) + "u\n#define START_SUMS " +
           std::to_string(START_SUMS) + "\n#define FINE_TAPS " + std::to_string(FINE_TAPS) +
           "\n#define FINE_FIRST " + std::to_string(FINE_FIRST) + "\n#define FINE_READOUTS " +
           std::to_string(FINE_READOUTS) + "\n#define RADIAL_RESTART " +
           std::to_string(RADIAL_RESTART) + "\n#define RADIAL_BLOCK " +
           std::to_string(RADIAL_BLOCK) + "\n#define RADIAL_SIMDS " + std::to_string(RADIAL_SIMDS) +
           "\n#define PHASE_RESIDUAL " + std::to_string(PHASE_RESIDUAL) +
           "\n#define PHASE_ARNOLDI " + std::to_string(PHASE_ARNOLDI) + "\n#define PHASE_UPDATE " +
           std::to_string(PHASE_UPDATE) + "\n#define PHASE_DONE " + std::to_string(PHASE_DONE) +
           "\n#define GEMM_ROWS " + std::to_string(GEMM_ROWS) + "u\n#define GEMM_COLUMNS " +
           std::to_string(GEMM_COLUMNS) + "u\n";
}

// slab.metal compiled after kernel_prelude.
std::shared_ptr<const Kernels> compile(MTL::Device* device, int64_t g) {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    auto k = std::make_shared<Kernels>();
    try {
        const Owned<MTL::Library> library =
            compile_library(device, kernel_prelude(g) + ALKALICHI_METAL_KERNELS);
        MTL::Library* l = library.get();
        k->pump = Owned(pipeline(device, l, "pump"));
        k->precondition = Owned(pipeline(device, l, "precondition"));
        k->drain = Owned(pipeline(device, l, "drain"));
        k->clear_outside = Owned(pipeline(device, l, "clear_outside"));
        k->multiply = Owned(pipeline(device, l, "multiply"));
        k->drive = Owned(pipeline(device, l, "drive"));
        k->warm = Owned(pipeline(device, l, "warm"));
        k->intensity = Owned(pipeline(device, l, "intensity_field"));
        k->dwell = Owned(pipeline(device, l, "dwell_sums"));
        k->coefficients = Owned(pipeline(device, l, "coefficients"));
        k->start_scale = Owned(pipeline(device, l, "start_scale"));
        k->advance_start = Owned(pipeline(device, l, "advance_start"));
        k->next_order = Owned(pipeline(device, l, "next_order"));
        k->update = Owned(pipeline(device, l, "update"));
        k->fill = Owned(pipeline(device, l, "fill"));
        k->copy = Owned(pipeline(device, l, "copy"));
        k->fine_rows = Owned(pipeline(device, l, "fine_rows"));
        k->fine_chi = Owned(pipeline(device, l, "fine_chi_2"));
        k->fine_chi_corners = Owned(pipeline(device, l, "fine_chi_4"));
        for (int32_t b = 0; b < DOT_BLOCK; ++b) {
            const std::string name = "dots_" + std::to_string(b + 1);
            k->dots[b] = Owned(pipeline(device, l, name.c_str()));
        }
        for (int32_t c = 0; c < ARNOLDI_DOTS; ++c) {
            const std::string name = "arnoldi_" + std::to_string(c + 1);
            k->arnoldi[c] = Owned(pipeline(device, l, name.c_str()));
        }
        k->radial_pixels = Owned(pipeline(device, l, "radial_pixels"));
        k->radial_block = Owned(pipeline(device, l, "radial_block"));
        k->radial_gemm = Owned(pipeline(device, l, "radial_gemm"));
        k->radial_arnoldi = Owned(pipeline(device, l, "radial_arnoldi"));
        k->radial_update = Owned(pipeline(device, l, "radial_update"));
        k->radial_residual = Owned(pipeline(device, l, "radial_residual"));
    } catch (...) {
        pool->release();
        throw;
    }
    pool->release();
    return k;
}

// The kernels for g ground states, compiled once per process.
std::shared_ptr<const Kernels> kernels_for(MTL::Device* device, int64_t g) {
    static std::mutex lock;
    static std::map<int64_t, std::shared_ptr<const Kernels>> compiled;
    std::lock_guard<std::mutex> hold(lock);
    auto found = compiled.find(g);
    if (found != compiled.end()) {
        return found->second;
    } else {
        return compiled[g] = compile(device, g);
    }
}

// Entries of defect_weight per window pixel: the 2K term weights of AK_DEFECT_WEIGHTS, the four of
// listed nodes, u of two axes, none with one axis.
int64_t weight_axes(const SlabTables& s) {
    if (s.listed) {
        return CORNERS;
    } else if (s.weights) {
        return 2 * s.n_defect;
    } else {
        return s.n_defect > 1 ? 1 : 0;
    }
}

template <class T> Buffer float_copy(MTL::Device* device, const std::vector<T>& values) {
    Buffer b = shared_buffer(device, values.size() * sizeof(float));
    std::copy(values.begin(), values.end(), host<float>(b));
    return b;
}

// Entries of node_index per window pixel.
int64_t index_axes(const SlabTables& s) { return s.listed ? CORNERS : 1; }

constexpr double TRANSPORT_NODES[2] = {0.0, 1.0}; // W/m^2: S = 0 at both, the fewest of an axis

// The transport slab's medium (slab.h): rate -lambda, S = S0 = 0, one intensity axis of two nodes
// (S = 0 needs no more).
struct TransportMedium {
    std::vector<double> zeros;
    ak_slab_medium medium;
    TransportMedium(const ak_slab_medium& m, double lambda)
        : zeros(std::size(TRANSPORT_NODES) * m.n_velocity * m.n_ground * m.n_ground, 0.0),
          medium(m) {
        medium.rate = -lambda;
        medium.n_nodes = static_cast<int32_t>(std::size(TRANSPORT_NODES));
        medium.nodes = TRANSPORT_NODES;
        medium.n_defect_nodes = 1;
        medium.defect_nodes = nullptr;
        medium.defect_mode = AK_DEFECT_INTERPOLATE;
        medium.generator = zeros.data();
        medium.outside = zeros.data(); // its first V g g entries
    }
};

// The box indices x By + j of the mask pixels, tile after tile: a run of them lies close in the box
// along both axes, so its intensities, and then its nodes, differ little.
std::vector<int32_t> tiled_pixels(const SlabTables& s) {
    std::vector<int32_t> order;
    order.reserve(static_cast<std::size_t>(s.pixels));
    for (int64_t x0 = 0; x0 < s.box_x; x0 += TILE_X) {
        for (int64_t j0 = 0; j0 < s.box_y; j0 += TILE_Y) {
            for (int64_t x = x0; x < std::min(x0 + TILE_X, s.box_x); ++x) {
                const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
                for (int64_t j = std::max(j0, span.start); j < std::min(j0 + TILE_Y, span.end);
                     ++j) {
                    order.push_back(static_cast<int32_t>(x * s.box_y + j));
                }
            }
        }
    }
    return order;
}

template <class T> Buffer device_copy(MTL::Device* device, const std::vector<T>& values) {
    Buffer b = shared_buffer(device, values.size() * sizeof(T));
    std::copy(values.begin(), values.end(), host<T>(b));
    return b;
}

// The convolution of the box: its pruned transforms where lit_plan.h plans them, and the
// multiplier in their order.
void build_convolution(MetalSlab& s) {
    const std::vector<double> full = full_multiplier(s);
    s.lit = make_lit_convolution(s);
    if (s.lit != nullptr) {
        s.multiplier32 = device_copy(s.device, lit_weight<float>(s.lit->row, s.lit->column, full));
    } else {
        s.multiplier32 = float_copy(s.device, full);
    }
}

// The device side and the transport slab of a slab whose host tables are built.
void build_device(MetalSlab& s, const ak_slab_medium& medium) {
    const Gpu& g = gpu();
    if (g.queue == nullptr) {
        throw Failure{AK_E_DEVICE};
    } else {
        s.device = g.device;
        s.queue = g.queue;
    }
    s.kernels = kernels_for(s.device, s.n_ground);
    s.packed_of = device_copy(s.device, packed_indices(s));
    s.generator32 = float_copy(s.device, s.generator);
    s.outside32 = float_copy(s.device, s.outside);
    const int64_t count = s.window_x * s.window_y;
    s.node_index =
        shared_buffer(s.device, static_cast<std::size_t>(index_axes(s) * count) * sizeof(int32_t));
    s.node_weight = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(float));
    s.defect_weight =
        shared_buffer(s.device, static_cast<std::size_t>(weight_axes(s) * count) * sizeof(float));
    s.inverse32 = shared_buffer(s.device, s.generator.size() * sizeof(float));
    s.inverse_outside32 = shared_buffer(s.device, s.outside.size() * sizeof(float));
    if (medium.convolution != nullptr) {
        s.radial = make_radial(s, medium);
        return; // no box: tau and the solve run on the HODLR matrix, unchecked
    }
    s.pixel_order = device_copy(s.device, tiled_pixels(s));
    build_convolution(s);
    make_lane(s, 0); // dwell_time and a one-lane solve
    s.transport_scale = s.rate > 0.0 ? std::exp2(std::round(std::log2(s.rate))) : 1.0;
    const TransportMedium transport(medium, s.transport_scale);
    const ak_metal_cpu& c = cpu();
    const ak_status made = c.create(&transport.medium, &s.transport);
    if (made != AK_OK) {
        throw Failure{made};
    }
    const std::vector<double> dark(static_cast<std::size_t>(s.window_x * s.window_y), 0.0);
    const ak_context ctx{nullptr, AK_HOST, 1, AK_F64, 0.0};
    const ak_status prepared = c.prepare(s.transport, &ctx, 0.0, dark.data());
    if (prepared != AK_OK) {
        throw Failure{prepared};
    }
}

// generator32 from the whole replaced generator, whose nodes may be more than before; prepare fills
// inverse32.
void narrow_table(MetalSlab& s) {
    const std::size_t bytes = s.generator.size() * sizeof(float);
    grow(s.device, s.generator32, bytes);
    grow(s.device, s.inverse32, bytes);
    narrow(s.generator.data(), host<float>(s.generator32), std::ssize(s.generator),
           Pool::physical_cores());
}

// generator32 from generator at the replaced nodes (ak_slab_set_tables).
void narrow_nodes(MetalSlab& s, const int64_t* nodes, int64_t count) {
    const int64_t gg = s.n_ground * s.n_ground, n_k = s.n_nodes * s.n_defect;
    float* device = host<float>(s.generator32);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t j = 0; j < count; ++j) {
            const int64_t first = (v * n_k + nodes[j]) * gg;
            std::copy_n(s.generator.begin() + first, gg, device + first);
        }
    }
}

} // namespace

// A VkFFT application on the box: its complex fields transformed in place.
struct Transform {
    VkFFTApplication app{};
    MTL::Buffer* buffer = nullptr; // VkFFT keeps the address of this pointer and of the size
    uint64_t bytes = 0;
    bool made = false;
    Transform() = default;
    Transform(const Transform&) = delete;
    Transform& operator=(const Transform&) = delete;
    ~Transform() {
        if (made) {
            deleteVkFFT(&app);
        }
    }
};

namespace {

std::unique_ptr<Transform> make_transform(const MetalSlab& s, const Buffer& box) {
    auto t = std::make_unique<Transform>();
    t->buffer = box.get();
    t->bytes = t->buffer->length();
    VkFFTConfiguration config{};
    config.FFTdim = 2;
    config.size[0] = static_cast<uint64_t>(s.box_y); // contiguous axis
    config.size[1] = static_cast<uint64_t>(s.box_x);
    config.numberBatches = static_cast<uint64_t>(box_fields(s));
    config.device = s.device;
    config.queue = s.queue;
    config.buffer = &t->buffer;
    config.bufferSize = &t->bytes;
    config.normalize = 0; // the multiplier holds 1 / (Bx By)
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const VkFFTResult result = initializeVkFFT(&t->app, config);
    pool->release();
    if (result != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    } else {
        t->made = true;
        return t;
    }
}

} // namespace

void make_lane(MetalSlab& s, int32_t lane) {
    if (s.box[lane].get() != nullptr) {
        return;
    }
    Buffer box = shared_buffer(
        s.device, static_cast<std::size_t>(box_fields(s) * s.box_x * s.box_y * AK_COMPLEX_PARTS) *
                      sizeof(float));
    if (s.lit == nullptr) {
        s.fft[lane] = make_transform(s, box);
    }
    s.box[lane] = std::move(box); // last: a lane whose transform failed is made again
}

MetalSlab::~MetalSlab() {
    const ak_metal_cpu* c = g_cpu_set ? &g_cpu : nullptr;
    if (c != nullptr && transport >= 0) {
        c->destroy(transport); // a failure leaves only that CPU slab behind
    }
}

Batch::Batch(const MetalSlab& s) : pool_(NS::AutoreleasePool::alloc()->init()) {
    buffer_ = s.queue->commandBuffer();
    encoder_ = buffer_ != nullptr ? buffer_->computeCommandEncoder() : nullptr;
    if (encoder_ == nullptr) {
        pool_->release();
        throw Failure{AK_E_DEVICE};
    }
}

Batch::~Batch() {
    if (!ended_) {
        encoder_->endEncoding();
    }
    pool_->release();
}

double gpu_ms(MTL::CommandBuffer* buffer) {
    buffer->waitUntilCompleted();
    if (buffer->status() != MTL::CommandBufferStatusCompleted) {
        throw Failure{AK_E_DEVICE};
    } else {
        return (buffer->GPUEndTime() - buffer->GPUStartTime()) * MS;
    }
}

double Batch::run() {
    encoder_->endEncoding();
    ended_ = true;
    buffer_->commit();
    return gpu_ms(buffer_);
}

Owned<MTL::CommandBuffer> Batch::run(MTL::SharedEvent* event, uint64_t value) {
    encoder_->endEncoding();
    ended_ = true;
    buffer_->encodeSignalEvent(event, value);
    buffer_->commit();
    while (event->signaledValue() < value && buffer_->status() != MTL::CommandBufferStatusError) {
        std::this_thread::yield();
    }
    // the caller's loads of the results come after the load of the signal
    std::atomic_thread_fence(std::memory_order_acquire);
    if (buffer_->status() == MTL::CommandBufferStatusError) {
        throw Failure{AK_E_DEVICE};
    } else {
        return Owned(buffer_->retain());
    }
}

std::shared_ptr<MetalSlab> find_slab(ak_slab id) { return g_slabs.find(id); }

namespace {

// Caller-owned shared MTLBuffers (ak_metal_buffer_*): retained by newBuffer until release.
std::mutex g_buffers_lock;
std::map<void*, std::pair<MTL::Buffer*, std::size_t>> g_buffers;

// The buffer, retained, with its created size, or nullptr if the handle is unknown; the caller
// releases the retained reference when done with it, so a concurrent release of the handle cannot
// free it underneath the caller.
MTL::Buffer* find_metal_buffer(void* handle, std::size_t* nbytes) {
    std::lock_guard<std::mutex> lock(g_buffers_lock);
    const auto found = g_buffers.find(handle);
    if (found == g_buffers.end()) {
        return nullptr;
    }
    *nbytes = found->second.second;
    MTL::Buffer* buffer = found->second.first;
    buffer->retain(); // the caller releases this reference; the registry keeps its own
    return buffer;
}

void register_metal_buffer(MTL::Buffer* buffer, std::size_t nbytes) {
    std::lock_guard<std::mutex> lock(g_buffers_lock);
    g_buffers.emplace(static_cast<void*>(buffer), std::make_pair(buffer, nbytes));
}

// False if the handle is unknown.
bool release_metal_buffer(void* handle) {
    std::lock_guard<std::mutex> lock(g_buffers_lock);
    const auto found = g_buffers.find(handle);
    if (found == g_buffers.end()) {
        return false;
    }
    MTL::Buffer* buffer = found->second.first;
    g_buffers.erase(found);
    buffer->release();
    return true;
}

// Device and storage mode, size and alignment of a retained buffer, released on failure.
ak_status check_held(MTL::Buffer* buffer, std::size_t nbytes, MTL::Device* device,
                     std::size_t need) {
    ak_status status = AK_OK;
    if (buffer->device() != device || buffer->storageMode() != MTL::StorageModeShared) {
        status = AK_E_DEVICE;
    } else if (nbytes < need) {
        status = AK_E_ARG;
    } else if (reinterpret_cast<std::uintptr_t>(buffer->contents()) % BUFFER_ALIGNMENT != 0) {
        status = AK_E_ALIGN;
    }
    if (status != AK_OK) {
        buffer->release();
    }
    return status;
}

} // namespace

ak_status check_metal_buffer(void* handle, MTL::Device* device, std::size_t need, void** contents,
                             MTL::Buffer** held) {
    std::size_t nbytes = 0;
    MTL::Buffer* buffer = find_metal_buffer(handle, &nbytes);
    if (buffer == nullptr) {
        return AK_E_ARG;
    }
    const ak_status status = check_held(buffer, nbytes, device, need);
    if (status != AK_OK) {
        return status;
    }
    *contents = buffer->contents();
    *held = buffer;
    return AK_OK;
}

ak_status check_metal_contents(const void* p, MTL::Device* device, std::size_t need,
                               MTL::Buffer** held) {
    MTL::Buffer* buffer = nullptr;
    std::size_t nbytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_buffers_lock);
        for (const auto& entry : g_buffers) {
            if (entry.second.first->contents() == p) {
                buffer = entry.second.first;
                nbytes = entry.second.second;
                buffer->retain();
                break;
            }
        }
    }
    if (buffer == nullptr) {
        return AK_E_ARG;
    }
    const ak_status status = check_held(buffer, nbytes, device, need);
    if (status != AK_OK) {
        return status;
    }
    *held = buffer;
    return AK_OK;
}

extern "C" AK_EXPORT ak_status ak_metal_buffer_create(int64_t nbytes, ak_metal_buffer* out) {
    if (out == nullptr || nbytes <= 0) {
        return AK_E_ARG;
    }
    try {
        MTL::Device* device = gpu().device;
        if (device == nullptr) {
            return AK_E_DEVICE;
        }
        const std::size_t size = (static_cast<std::size_t>(nbytes) + BUFFER_ALIGNMENT - 1) /
                                 BUFFER_ALIGNMENT * BUFFER_ALIGNMENT;
        MTL::Buffer* buffer =
            device->newBuffer(static_cast<NS::UInteger>(size), MTL::ResourceStorageModeShared);
        if (buffer == nullptr) {
            return AK_E_MEMORY;
        }
        register_metal_buffer(buffer, size);
        out->buffer = buffer;
        return AK_OK;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT void* ak_metal_buffer_ptr(const ak_metal_buffer* buffer) {
    if (buffer == nullptr || buffer->buffer == nullptr) {
        return nullptr;
    }
    std::size_t nbytes = 0;
    MTL::Buffer* held = find_metal_buffer(buffer->buffer, &nbytes);
    if (held == nullptr) {
        return nullptr;
    }
    void* contents = held->contents();
    held->release(); // the registry keeps the buffer alive until ak_metal_buffer_release
    return contents;
}

extern "C" AK_EXPORT ak_status ak_metal_buffer_release(ak_metal_buffer* buffer) {
    if (buffer == nullptr || buffer->buffer == nullptr || !release_metal_buffer(buffer->buffer)) {
        return AK_E_ARG;
    }
    buffer->buffer = nullptr;
    return AK_OK;
}

namespace {

ak_status copy_metal_buffer(const ak_metal_buffer* buffer, const void* host, int64_t nbytes,
                            bool to_host) {
    if (buffer == nullptr || buffer->buffer == nullptr || host == nullptr || nbytes < 0) {
        return AK_E_ARG;
    }
    std::size_t size = 0;
    MTL::Buffer* held = find_metal_buffer(buffer->buffer, &size);
    if (held == nullptr) {
        return AK_E_ARG;
    }
    if (static_cast<std::size_t>(nbytes) > size) {
        held->release();
        return AK_E_ARG;
    }
    if (to_host) {
        std::memcpy(const_cast<void*>(host), held->contents(), static_cast<std::size_t>(nbytes));
    } else {
        std::memcpy(held->contents(), host, static_cast<std::size_t>(nbytes));
    }
    held->release();
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_metal_buffer_copy_from_host(const ak_metal_buffer* buffer,
                                                              const void* src, int64_t nbytes) {
    try {
        return copy_metal_buffer(buffer, src, nbytes, false);
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_metal_buffer_copy_to_host(void* dst,
                                                            const ak_metal_buffer* buffer,
                                                            int64_t nbytes) {
    try {
        return copy_metal_buffer(buffer, dst, nbytes, true);
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

ak_status check_state_context(const ak_context* ctx) {
    if (ctx == nullptr) {
        return AK_E_ARG;
    }
    if (ctx->precision != AK_F64 && ctx->precision != AK_F32) {
        return AK_E_SHAPE;
    }
    return ctx->memory == AK_HOST ? AK_OK : AK_E_DEVICE;
}

const ak_metal_cpu& cpu() {
    std::lock_guard<std::mutex> lock(g_cpu_lock);
    if (!g_cpu_set) {
        throw Failure{AK_E_PLAN};
    } else {
        return g_cpu;
    }
}

Buffer shared_buffer(MTL::Device* device, std::size_t bytes) {
    const std::size_t size = std::max<std::size_t>(bytes, MIN_BUFFER_BYTES);
    Buffer b(device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (b.get() == nullptr) {
        throw Failure{AK_E_MEMORY};
    } else {
        std::fill_n(static_cast<char*>(b.get()->contents()), size, char{0});
    }
    return b;
}

void grow(MTL::Device* device, Buffer& b, std::size_t bytes) {
    if (b.get()->length() < bytes) {
        b = shared_buffer(device, bytes);
    }
}

Geo geometry(const MetalSlab& s, int64_t v) {
    return {static_cast<uint32_t>(s.box_x),
            static_cast<uint32_t>(s.box_y),
            static_cast<uint32_t>(s.window_x),
            static_cast<uint32_t>(s.window_y),
            static_cast<uint32_t>(s.offset_x),
            static_cast<uint32_t>(s.offset_y),
            static_cast<uint32_t>(s.pixels),
            static_cast<uint32_t>(s.n_nodes),
            static_cast<uint32_t>(v),
            static_cast<float>(s.rate),
            static_cast<uint32_t>(s.n_defect),
            static_cast<uint32_t>(s.weights ? s.n_base : 0),
            s.listed ? 1U : 0U};
}

Geo geometry(const MetalSlab& s, int64_t v, const DeviceInverses& inverses) {
    Geo geo = geometry(s, v);
    geo.exact = inverses.count > 0 ? 1 : 0;
    return geo;
}

// The listed nodes and weights of window row x on the host (float64) and the device.
void copy_listed(MetalSlab& s, const double* intensity, int64_t x) {
    const int64_t pixels = s.window_x * s.window_y;
    const int64_t first = x * s.window_y * CORNERS, end = first + s.window_y * CORNERS;
    for (int64_t w = x * s.window_y; w < (x + 1) * s.window_y; ++w) {
        read_listed(intensity, pixels, w, s.host_index.data() + CORNERS * w,
                    s.host_defect_weight.data() + CORNERS * w);
    }
    std::copy(s.host_index.data() + first, s.host_index.data() + end,
              host<int32_t>(s.node_index) + first);
    std::copy(s.host_defect_weight.data() + first, s.host_defect_weight.data() + end,
              host<float>(s.defect_weight) + first);
}

// The node lookup of window row x: index and weights on the host (float64) and the device; two
// axes read I_d at intensity[Wx Wy + w], AK_DEFECT_WEIGHTS its 2K term weights at intensity[(1 +
// l) Wx Wy + w] on node index i K (native/cpu/slab.cpp lookup_nodes).
void lookup_row(MetalSlab& s, const double* intensity, int64_t x) {
    int32_t* device_index = host<int32_t>(s.node_index);
    float* device_weight = host<float>(s.node_weight);
    float* device_defect = host<float>(s.defect_weight);
    const int64_t pixels = s.window_x * s.window_y;
    for (int64_t w = x * s.window_y; w < (x + 1) * s.window_y; ++w) {
        const auto k = static_cast<std::size_t>(w);
        node_lookup(s.nodes.data(), s.n_nodes, intensity[w], s.host_index[k], s.host_weight[k]);
        if (s.weights) {
            s.host_index[k] = static_cast<int32_t>(s.host_index[k] * s.n_defect);
            for (int64_t l = 0; l < 2 * s.n_defect; ++l) {
                const auto at = static_cast<std::size_t>((l * pixels) + w);
                s.host_defect_weight[at] = intensity[((1 + l) * pixels) + w];
                device_defect[at] = static_cast<float>(s.host_defect_weight[at]);
            }
        } else if (s.n_defect > 1) {
            int32_t d = 0;
            node_lookup(s.defect_nodes.data(), s.n_defect, intensity[pixels + w], d,
                        s.host_defect_weight[k]);
            s.host_index[k] = static_cast<int32_t>(s.host_index[k] * s.n_defect + d);
            device_defect[w] = static_cast<float>(s.host_defect_weight[k]);
        }
        device_index[w] = s.host_index[k];
        device_weight[w] = static_cast<float>(s.host_weight[k]);
    }
}

// pixel_order's pixels of pixel-kernel group `group`, after the node lookup, in order of (key, box
// index), key the (first) node index on the window, -1 off it: the order changes no arithmetic.
void order_group(MetalSlab& s, int64_t group) {
    int32_t* order = host<int32_t>(s.pixel_order);
    const int64_t first = group * PIXEL_GROUP;
    const int64_t count = std::min<int64_t>(PIXEL_GROUP, s.pixels - first), axes = index_axes(s);
    std::array<std::pair<int32_t, int32_t>, PIXEL_GROUP> keyed; // (key, box index)
    for (int64_t i = 0; i < count; ++i) {
        const int32_t k = order[first + i];
        const int64_t wx = k / s.box_y - s.offset_x, wy = k % s.box_y - s.offset_y;
        const bool window = wx >= 0 && wx < s.window_x && wy >= 0 && wy < s.window_y;
        keyed[static_cast<std::size_t>(i)] = {
            window ? s.host_index[static_cast<std::size_t>(axes * (wx * s.window_y + wy))] : -1, k};
    }
    std::sort(keyed.begin(), keyed.begin() + count);
    for (int64_t i = 0; i < count; ++i) {
        order[first + i] = keyed[static_cast<std::size_t>(i)].second;
    }
}

void lookup_nodes(MetalSlab& s, const double* intensity, int32_t threads) {
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.host_index.resize(static_cast<std::size_t>(index_axes(s)) * count);
    s.host_weight.resize(count);
    s.host_defect_weight.resize(static_cast<std::size_t>(weight_axes(s)) * count);
    const auto row = s.listed ? copy_listed : lookup_row;
    parallel_for(s.window_x, threads, LOOKUP_ROWS,
                 [&s, intensity, row](int64_t x, int32_t) { row(s, intensity, x); });
    if (s.radial == nullptr) { // a radial slab runs no pixel kernel
        parallel_for((s.pixels + PIXEL_GROUP - 1) / PIXEL_GROUP, threads, ORDER_GROUPS,
                     [&s](int64_t group, int32_t) { order_group(s, group); });
    }
}

void prepare(MetalSlab& s, const ak_context& ctx, double tau, const double* intensity) {
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    lookup_nodes(s, intensity, threads);
    finish_prepare(s, tau, threads);
}

void finish_prepare(MetalSlab& s, double tau, int32_t threads) {
    const std::vector<int64_t> window = window_nodes(s, s.host_index);
    invert_window(s, tau, window, threads);
    if (four_nodes(s)) {
        number_cells(s, s.host_index.data());
    }
    const int64_t gg = s.n_ground * s.n_ground, nodes = s.n_nodes * s.n_defect;
    const auto count = static_cast<int64_t>(window.size());
    float* inverse32 = host<float>(s.inverse32);
    parallel_for(s.n_velocity * count, threads, NARROW_NODES, [&](int64_t t, int32_t) {
        const int64_t at = (t / count * nodes + window[static_cast<std::size_t>(t % count)]) * gg;
        std::copy(s.inverse.begin() + at, s.inverse.begin() + at + gg, inverse32 + at);
    });
    std::copy(s.inverse_outside.begin(), s.inverse_outside.end(), host<float>(s.inverse_outside32));
}

DeviceInverses::DeviceInverses(MTL::Device* device)
    : slot(shared_buffer(device, 0)), blocks(shared_buffer(device, 0)) {}

double DeviceInverses::bytes() const {
    return static_cast<double>(slot.get()->length() + blocks.get()->length());
}

void pixel_inverses(const MetalSlab& s, int64_t v, double tau, int32_t threads,
                    PixelInverses& out) {
    if (four_nodes(s)) {
        const WindowLookup window{s.host_index.data(), s.host_weight.data(),
                                  s.host_defect_weight.data()};
        invert_pixels(s, v, tau, window, threads, out);
    } else {
        out.count = 0;
    }
}

void store_inverses(const MetalSlab& s, std::span<const PixelInverses> classes, int32_t threads,
                    DeviceInverses& out) {
    const int64_t gg = s.n_ground * s.n_ground;
    out.count = 0;
    for (const PixelInverses& own : classes) {
        out.count += own.count;
    }
    if (out.count == 0) {
        return;
    }
    const auto pixels = static_cast<std::size_t>(s.window_x * s.window_y);
    grow(s.device, out.slot, classes.size() * pixels * sizeof(int32_t));
    grow(s.device, out.blocks, static_cast<std::size_t>(out.count * gg) * sizeof(float));
    int32_t* slot = host<int32_t>(out.slot);
    int64_t first = 0; // the class's first block
    for (const PixelInverses& own : classes) {
        slot = std::transform(own.slot.begin(), own.slot.end(), slot, [first](int32_t k) {
            return k < 0 ? k : static_cast<int32_t>(first + k);
        });
        narrow(own.blocks.data(), host<float>(out.blocks) + first * gg, own.count * gg, threads);
        first += own.count;
    }
}

void dispatch_pixels(Batch& batch, const MetalSlab& s, MTL::ComputePipelineState* pipe) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    e->setComputePipelineState(pipe);
    e->dispatchThreads(MTL::Size(static_cast<NS::UInteger>(s.pixels), 1, 1),
                       MTL::Size(PIXEL_GROUP, 1, 1));
}

namespace {

// encode_transform by VkFFT, for a box that has no pruned transforms.
void encode_vkfft(Batch& batch, const MetalSlab& s, int32_t lane) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, 0);
    const MTL::Size grid(static_cast<NS::UInteger>(s.box_x * s.box_y), 1, 1);
    const MTL::Size threads(PIXEL_GROUP, 1, 1);
    VkFFTLaunchParams launch{};
    launch.commandBuffer = batch.buffer();
    launch.commandEncoder = e;
    e->setComputePipelineState(s.kernels->clear_outside.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(s.box[lane].get(), 0, 2);
    e->dispatchThreads(grid, threads);
    if (VkFFTAppend(&s.fft[lane]->app, FFT_FORWARD, &launch) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    }
    e->setComputePipelineState(s.kernels->multiply.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.multiplier32.get(), 0, 1);
    e->setBuffer(s.box[lane].get(), 0, 2);
    e->dispatchThreads(grid, threads);
    if (VkFFTAppend(&s.fft[lane]->app, FFT_INVERSE, &launch) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    }
}

} // namespace

void encode_transform(Batch& batch, const MetalSlab& s, int32_t lane) {
    if (s.lit != nullptr) {
        encode_lit_convolution(batch, s, lane);
    } else {
        encode_vkfft(batch, s, lane);
    }
}

namespace {

// encode_operator with the pump's scale (index 9) bound by the caller.
void encode_scaled_operator(Batch& batch, const MetalSlab& s, int64_t v,
                            const DeviceInverses& exact, MTL::Buffer* y, std::size_t y_at,
                            MTL::Buffer* stored, std::size_t stored_at, MTL::Buffer* out,
                            std::size_t out_at, int32_t lane) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v, exact);
    const uint32_t subtract = 1;
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(s.node_index.get(), 0, 2);
    e->setBuffer(s.node_weight.get(), 0, 3);
    e->setBuffer(s.inverse32.get(), 0, 4);
    e->setBuffer(s.generator32.get(), 0, 5);
    e->setBuffer(s.inverse_outside32.get(), 0, 6);
    e->setBuffer(s.outside32.get(), 0, 7);
    e->setBuffer(y, y_at, 8);
    e->setBuffer(stored, stored_at, 10);
    e->setBuffer(s.box[lane].get(), 0, 11);
    e->setBuffer(s.defect_weight.get(), 0, 12);
    e->setBuffer(s.pixel_order.get(), 0, 13);
    e->setBuffer(exact.slot.get(), 0, 14);
    e->setBuffer(exact.blocks.get(), 0, 15);
    dispatch_pixels(batch, s, s.kernels->pump.get());
    encode_transform(batch, s, lane);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(stored, stored_at, 2);
    e->setBuffer(s.box[lane].get(), 0, 3);
    e->setBuffer(out, out_at, 4);
    e->setBytes(&subtract, sizeof(subtract), 5);
    e->setBuffer(s.pixel_order.get(), 0, 6);
    dispatch_pixels(batch, s, s.kernels->drain.get());
}

} // namespace

void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                     MTL::Buffer* y, std::size_t y_at, float scale, MTL::Buffer* stored,
                     std::size_t stored_at, MTL::Buffer* out, std::size_t out_at, int32_t lane) {
    batch.encoder()->setBytes(&scale, sizeof(scale), 9);
    encode_scaled_operator(batch, s, v, exact, y, y_at, stored, stored_at, out, out_at, lane);
}

void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                     MTL::Buffer* y, std::size_t y_at, MTL::Buffer* scale, std::size_t scale_at,
                     MTL::Buffer* stored, std::size_t stored_at, MTL::Buffer* out,
                     std::size_t out_at, int32_t lane) {
    batch.encoder()->setBuffer(scale, scale_at, 9);
    encode_scaled_operator(batch, s, v, exact, y, y_at, stored, stored_at, out, out_at, lane);
}

void encode_precondition(Batch& batch, const MetalSlab& s, int64_t v, const DeviceInverses& exact,
                         MTL::Buffer* y, MTL::Buffer* delta, std::size_t delta_at) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v, exact);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(s.node_index.get(), 0, 2);
    e->setBuffer(s.node_weight.get(), 0, 3);
    e->setBuffer(s.inverse32.get(), 0, 4);
    e->setBuffer(s.inverse_outside32.get(), 0, 5);
    e->setBuffer(y, 0, 6);
    e->setBuffer(delta, delta_at, 7);
    e->setBuffer(s.defect_weight.get(), 0, 8);
    e->setBuffer(s.pixel_order.get(), 0, 9);
    e->setBuffer(exact.slot.get(), 0, 10);
    e->setBuffer(exact.blocks.get(), 0, 11);
    dispatch_pixels(batch, s, s.kernels->precondition.get());
}

double dwell_time(const MetalSlab& s, const double* intensity) {
    const int64_t count = s.window_x * s.window_y;
    const auto groups = static_cast<std::size_t>((count + SWEEP_CHUNK - 1) / SWEEP_CHUNK);
    Buffer values = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(float));
    Buffer partial = shared_buffer(s.device, 2 * groups * sizeof(float));
    std::copy(intensity, intensity + count, host<float>(values));
    Batch batch(s);
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, 0);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(values.get(), 0, 2);
    e->setBuffer(s.box[0].get(), 0, 3);
    e->setBuffer(s.pixel_order.get(), 0, 4);
    dispatch_pixels(batch, s, s.kernels->intensity.get());
    encode_transform(batch, s, 0);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(values.get(), 0, 2);
    e->setBuffer(s.box[0].get(), 0, 3);
    e->setBuffer(partial.get(), 0, 4);
    e->setComputePipelineState(s.kernels->dwell.get());
    e->dispatchThreadgroups(MTL::Size(groups, 1, 1), MTL::Size(SWEEP_THREADS, 1, 1));
    batch.run();
    const float* sums = host<float>(partial);
    double spread = 0.0, norm = 0.0;
    for (std::size_t group = 0; group < groups; ++group) {
        spread += sums[2 * group];
        norm += sums[2 * group + 1];
    }
    return norm > 0.0 ? spread / norm : 0.0;
}

extern "C" AK_EXPORT int32_t ak_metal_abi_version() { return AK_ABI_VERSION; }

extern "C" AK_EXPORT int32_t ak_metal_device_count() {
    try {
        return gpu().queue != nullptr ? 1 : 0;
    } catch (...) { // std::bad_alloc
        return 0;
    }
}

extern "C" AK_EXPORT ak_status ak_metal_set_cpu(const ak_metal_cpu* table) {
    if (table == nullptr || table->create == nullptr || table->destroy == nullptr ||
        table->prepare == nullptr || table->apply == nullptr) {
        return AK_E_ARG;
    }
    std::lock_guard<std::mutex> lock(g_cpu_lock);
    g_cpu = *table;
    g_cpu_set = true;
    return AK_OK;
}

extern "C" AK_EXPORT ak_status ak_metal_slab_stats(ak_slab slab, ak_metal_stats* out) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        if (out == nullptr) {
            return AK_E_ARG;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        *out = found->stats;
        return AK_OK;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_create(const ak_slab_medium* medium, ak_slab* out) {
    if (medium == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    try {
        auto slab = std::make_shared<MetalSlab>();
        const ak_status status = build_tables(*medium, *slab, medium->convolution != nullptr);
        if (status != AK_OK) {
            return status;
        }
        build_device(*slab, *medium);
        *out = g_slabs.add(std::move(slab));
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_destroy(ak_slab slab) {
    try {
        return g_slabs.remove(slab) ? AK_OK : AK_E_PLAN;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_set_tables(ak_slab slab, const double* generator,
                                                  const int64_t* nodes, int64_t count) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = set_generator(*found, generator, nodes, count);
        if (status != AK_OK) {
            return status;
        } else if (nodes == nullptr) {
            narrow_table(*found);
        } else {
            narrow_nodes(*found, nodes, count);
        }
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or std::system_error from the lock
        return AK_E_MEMORY;
    }
}
