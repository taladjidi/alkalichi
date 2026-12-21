// Tier-2 plane slab operator on the Apple GPU (ak_slab_create and _destroy of alkalichi/metal.h):
// the device, the kernels, the registry, the float32 tables, the
// VkFFT transform of the box. The only translation unit that includes vkFFT.h, which holds
// metal-cpp's implementation (NS_PRIVATE_IMPLEMENTATION and the like).
// vkFFT.h first: it defines the metal-cpp implementation macros before Metal.hpp is included.
#include <vkFFT.h>

#include "slab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <thread>

#include "export.h"
#include "kernels_source.h"
#include "pool.h"
#include "radial.h"
#include "radial_control.h"
#include "slab_fine.h"
#include "slab_pixel.h"
#include "slab_registry.h"

namespace {

constexpr int FFT_FORWARD = -1, FFT_INVERSE = 1; // VkFFTAppend directions
constexpr uint64_t COALESCED_BYTES = 16;     // VkFFT coalescedMemory: 32 or 64 split an axis of the
                                             // 1125^2 box (2026-12-03-metal-kernels.md)
constexpr int64_t LOOKUP_ROWS = 16;          // window rows per pool chunk of the node lookup
constexpr int64_t NARROW_NODES = 64;         // g x g inverses per pool chunk of their float32 copy
constexpr std::size_t MIN_BUFFER_BYTES = 16; // least bytes of a buffer: none is made empty
constexpr std::size_t BUFFER_ALIGNMENT = 256; // bytes: ak_metal_buffer_create rounds up to this
constexpr uint32_t MULTIPLY_GROUP_X = 64, MULTIPLY_GROUP_Y = 4; // threads of a multiply group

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

// The defines slab.metal takes from the host: its one definition of each value is slab.h's,
// slab_fine.h's or radial_control.h's.
std::string kernel_prelude(int64_t g) {
    return "#define G " + std::to_string(g) + "\n#define SWEEP_THREADS " +
           std::to_string(SWEEP_THREADS) + "u\n#define SWEEP_CHUNK " + std::to_string(SWEEP_CHUNK) +
           "u\n#define FINE_TAPS " + std::to_string(FINE_TAPS) + "\n#define FINE_FIRST " +
           std::to_string(FINE_FIRST) + "\n#define FINE_READOUTS " + std::to_string(FINE_READOUTS) +
           "\n#define RADIAL_RESTART " + std::to_string(RADIAL_RESTART) +
           "\n#define RADIAL_BLOCK " + std::to_string(RADIAL_BLOCK) + "\n#define RADIAL_SIMDS " +
           std::to_string(RADIAL_SIMDS) + "\n#define PHASE_RESIDUAL " +
           std::to_string(PHASE_RESIDUAL) + "\n#define PHASE_ARNOLDI " +
           std::to_string(PHASE_ARNOLDI) + "\n#define PHASE_UPDATE " +
           std::to_string(PHASE_UPDATE) + "\n#define PHASE_DONE " + std::to_string(PHASE_DONE) +
           "\n#define GEMM_ROWS " + std::to_string(GEMM_ROWS) + "u\n#define GEMM_COLUMNS " +
           std::to_string(GEMM_COLUMNS) + "u\n";
}

// slab.metal compiled after kernel_prelude, fast math off (the float32 error budget of
// 2026-12-03-metal-kernels.md assumes IEEE division and no reassociation).
std::shared_ptr<const Kernels> compile(MTL::Device* device, int64_t g) {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const std::string source = kernel_prelude(g) + ALKALICHI_METAL_KERNELS;
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    options->setFastMathEnabled(false);
    NS::Error* error = nullptr;
    Owned<MTL::Library> library(device->newLibrary(
        NS::String::string(source.c_str(), NS::UTF8StringEncoding), options, &error));
    options->release();
    if (library.get() == nullptr) {
        pool->release();
        throw Failure{AK_E_PLAN};
    }
    auto k = std::make_shared<Kernels>();
    MTL::Library* l = library.get();
    try {
        k->pump = Owned(pipeline(device, l, "pump"));
        k->precondition = Owned(pipeline(device, l, "precondition"));
        k->drain = Owned(pipeline(device, l, "drain"));
        k->multiply = Owned(pipeline(device, l, "multiply"));
        k->drive = Owned(pipeline(device, l, "drive"));
        k->warm = Owned(pipeline(device, l, "warm"));
        k->intensity = Owned(pipeline(device, l, "intensity_field"));
        k->dwell = Owned(pipeline(device, l, "dwell_sums"));
        k->coefficients = Owned(pipeline(device, l, "coefficients"));
        k->start_scale = Owned(pipeline(device, l, "start_scale"));
        k->update = Owned(pipeline(device, l, "update"));
        k->fill = Owned(pipeline(device, l, "fill"));
        k->copy = Owned(pipeline(device, l, "copy"));
        k->fine_rows = Owned(pipeline(device, l, "fine_rows"));
        k->fine_chi = Owned(pipeline(device, l, "fine_chi"));
        k->fine_chi_grid = Owned(pipeline(device, l, "fine_chi_grid"));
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

// Planes of defect_weight per window pixel: the 2K term weights of AK_DEFECT_WEIGHTS, u of two
// axes, none with one axis.
int64_t weight_axes(const SlabTables& s) {
    if (s.weights) {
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

// The transport slab's medium (slab.h): rate -lambda, S = S0 = 0, one intensity axis (S = 0 needs
// no second, nor term weights).
struct TransportMedium {
    std::vector<double> zeros;
    ak_slab_medium medium;
    TransportMedium(const ak_slab_medium& m, double lambda)
        : zeros(static_cast<std::size_t>(m.n_nodes) * m.n_velocity * m.n_ground * m.n_ground, 0.0),
          medium(m) {
        medium.rate = -lambda;
        medium.n_defect_nodes = 1;
        medium.defect_nodes = nullptr;
        medium.defect_mode = AK_DEFECT_INTERPOLATE;
        medium.generator = zeros.data();
        medium.outside = zeros.data(); // its first V g g entries
    }
};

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
    const std::vector<int32_t> packed = packed_indices(s);
    s.packed_of = shared_buffer(s.device, packed.size() * sizeof(int32_t));
    std::copy(packed.begin(), packed.end(), host<int32_t>(s.packed_of));
    s.kernel = shared_buffer(s.device, s.multiplier.size() * 2 * sizeof(float));
    float* kernel = host<float>(s.kernel);
    for (std::size_t i = 0; i < s.multiplier.size(); ++i) {
        kernel[2 * i] = static_cast<float>(s.multiplier[i]);
        kernel[2 * i + 1] = 0.0f;
    }
    s.generator32 = float_copy(s.device, s.generator);
    s.outside32 = float_copy(s.device, s.outside);
    const int64_t count = s.window_x * s.window_y;
    s.node_index = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(int32_t));
    s.node_weight = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(float));
    s.defect_weight =
        shared_buffer(s.device, static_cast<std::size_t>(weight_axes(s) * count) * sizeof(float));
    s.pixel_order =
        shared_buffer(s.device, static_cast<std::size_t>(s.box_x * s.box_y) * sizeof(int32_t));
    s.inverse32 = shared_buffer(s.device, s.generator.size() * sizeof(float));
    s.inverse_outside32 = shared_buffer(s.device, s.outside.size() * sizeof(float));
    if (medium.convolution != nullptr) {
        s.radial = make_radial(s, medium);
        return; // no box: tau and the solve run on the HODLR matrix, unchecked
    }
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

} // namespace

// A VkFFT application on the box: g real fields of Bx x By transformed in place, either a
// convolution (the transforms and the product with the slab's kernel in one VkFFTAppend) or the
// transforms alone (the product by the multiply kernel between them).
struct Transform {
    VkFFTApplication app{};
    MTL::Buffer* buffer = nullptr; // VkFFT keeps the address of these pointers and of the sizes
    uint64_t bytes = 0;
    MTL::Buffer* kernel = nullptr;
    uint64_t kernel_bytes = 0;
    bool made = false;
    bool convolution = false;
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

// Whether n has no prime factor above 5: the box sides whose convolution was checked against the
// separable transforms (2026-12-13, sides 6 to 2400).
bool five_smooth(int64_t n) {
    for (const int64_t p : {2, 3, 5}) {
        while (n % p == 0) {
            n /= p;
        }
    }
    return n == 1;
}

VkFFTResult initialize(VkFFTApplication& app, const VkFFTConfiguration& config) {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const VkFFTResult result = initializeVkFFT(&app, config);
    pool->release();
    return result;
}

// The convolution where VkFFT plans it in one upload an axis (one split into several gives wrong
// sums) and its shaders compile (a 1458 side does not), else the separable transforms.
void make_transform(MetalSlab& s, int32_t lane) {
    s.fft[lane] = std::make_unique<Transform>();
    Transform& t = *s.fft[lane];
    t.buffer = s.box[lane].get();
    t.bytes = t.buffer->length();
    t.kernel = s.kernel.get();
    t.kernel_bytes = t.kernel->length();
    VkFFTConfiguration config{};
    config.FFTdim = 2;
    config.size[0] = static_cast<uint64_t>(s.box_y); // contiguous axis
    config.size[1] = static_cast<uint64_t>(s.box_x);
    config.performR2C = 1; // in place: rows padded to 2 (By / 2 + 1) floats
    config.device = s.device;
    config.queue = s.queue;
    config.buffer = &t.buffer;
    config.bufferSize = &t.bytes;
    config.normalize = 0; // the kernel holds 1 / (Bx By); vkfft_metal_convolution.patch keeps
                          // the convolution's inverse unscaled too
    config.coalescedMemory = COALESCED_BYTES;
    if (five_smooth(s.box_x) && five_smooth(s.box_y)) {
        VkFFTConfiguration convolution = config;
        // the g fields as coordinate features share the kernel's one plane (the patch)
        convolution.coordinateFeatures = static_cast<uint64_t>(s.n_ground);
        convolution.performConvolution = 1;
        convolution.kernel = &t.kernel;
        convolution.kernelSize = &t.kernel_bytes;
        if (initialize(t.app, convolution) != VKFFT_SUCCESS) {
            // initializeVkFFT deleted (and zeroed) the application: the separable plan below
        } else if (t.app.localFFTPlan->numAxisUploads[0] == 1 &&
                   t.app.localFFTPlan->numAxisUploads[1] == 1) {
            t.made = true;
            t.convolution = true;
            return;
        } else {
            deleteVkFFT(&t.app); // zeroes the application
        }
    }
    config.numberBatches = static_cast<uint64_t>(s.n_ground);
    if (initialize(t.app, config) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    } else {
        t.made = true;
    }
}

} // namespace

void make_lane(MetalSlab& s, int32_t lane) {
    // a transform that failed is made again, on a new box
    if (s.fft[lane] == nullptr || !s.fft[lane]->made) {
        s.box[lane] = shared_buffer(
            s.device, static_cast<std::size_t>(s.n_ground * s.box_x * 2 * s.half) * sizeof(float));
        make_transform(s, lane);
    }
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

// Caller-owned shared MTLBuffers (ak_metal_buffer_*): retained by newBuffer until release.
std::mutex g_buffers_lock;
std::map<void*, std::pair<MTL::Buffer*, std::size_t>> g_buffers;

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

ak_status check_metal_buffer(void* handle, MTL::Device* device, std::size_t need, void** contents,
                             MTL::Buffer** held) {
    std::size_t nbytes = 0;
    MTL::Buffer* buffer = find_metal_buffer(handle, &nbytes);
    if (buffer == nullptr) {
        return AK_E_ARG;
    }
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
    ak_status status = AK_OK;
    if (buffer->device() != device || buffer->storageMode() != MTL::StorageModeShared) {
        status = AK_E_DEVICE;
    } else if (nbytes < need) {
        status = AK_E_ARG;
    } else if (reinterpret_cast<std::uintptr_t>(p) % BUFFER_ALIGNMENT != 0) {
        status = AK_E_ALIGN;
    }
    if (status != AK_OK) {
        buffer->release();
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

Geo geometry(const MetalSlab& s, int64_t v) {
    return {static_cast<uint32_t>(s.box_x),    static_cast<uint32_t>(s.box_y),
            static_cast<uint32_t>(2 * s.half), static_cast<uint32_t>(s.half),
            static_cast<uint32_t>(s.window_x), static_cast<uint32_t>(s.window_y),
            static_cast<uint32_t>(s.offset_x), static_cast<uint32_t>(s.offset_y),
            static_cast<uint32_t>(s.pixels),   static_cast<uint32_t>(s.n_nodes),
            static_cast<uint32_t>(v),          static_cast<float>(s.rate),
            static_cast<uint32_t>(s.n_defect), static_cast<uint32_t>(s.weights ? s.n_base : 0)};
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

// pixel_order of the pixel-kernel group tiles (PIXEL_GROUP_Y box rows by PIXEL_GROUP_X columns,
// clipped at the box edge) of tile row `tile_x`, after the node lookup: each tile's box indices in
// order of (key, index), key the node index on the window, -1 on the mask off it, -2 off the mask.
// A thread computes one pixel of its own tile either way: the order changes no arithmetic.
void order_tile_row(MetalSlab& s, int64_t tile_x) {
    const int32_t* packed = host<int32_t>(s.packed_of);
    int32_t* order = host<int32_t>(s.pixel_order);
    const int64_t x0 = tile_x * PIXEL_GROUP_Y, x1 = std::min<int64_t>(x0 + PIXEL_GROUP_Y, s.box_x);
    std::vector<std::pair<int32_t, int32_t>> tile; // (key, box index)
    for (int64_t j0 = 0; j0 < s.box_y; j0 += PIXEL_GROUP_X) {
        const int64_t j1 = std::min<int64_t>(j0 + PIXEL_GROUP_X, s.box_y);
        tile.clear();
        for (int64_t x = x0; x < x1; ++x) {
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t k = x * s.box_y + j, wx = x - s.offset_x, wy = j - s.offset_y;
                const bool window = wx >= 0 && wx < s.window_x && wy >= 0 && wy < s.window_y;
                const int32_t key =
                    packed[k] < 0 ? -2
                    : window      ? s.host_index[static_cast<std::size_t>(wx * s.window_y + wy)]
                                  : -1;
                tile.emplace_back(key, static_cast<int32_t>(k));
            }
        }
        std::sort(tile.begin(), tile.end());
        auto next = tile.begin();
        for (int64_t x = x0; x < x1; ++x) {
            for (int64_t j = j0; j < j1; ++j) {
                order[x * s.box_y + j] = (next++)->second;
            }
        }
    }
}

void lookup_nodes(MetalSlab& s, const double* intensity, int32_t threads) {
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.host_index.resize(count);
    s.host_weight.resize(count);
    s.host_defect_weight.resize(static_cast<std::size_t>(weight_axes(s)) * count);
    parallel_for(s.window_x, threads, LOOKUP_ROWS,
                 [&s, intensity](int64_t x, int32_t) { lookup_row(s, intensity, x); });
    if (s.radial == nullptr) { // a radial slab runs no pixel kernel
        parallel_for((s.box_x + PIXEL_GROUP_Y - 1) / PIXEL_GROUP_Y, threads, 1,
                     [&s](int64_t tile_x, int32_t) { order_tile_row(s, tile_x); });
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
    const int64_t gg = s.n_ground * s.n_ground, nodes = s.n_nodes * s.n_defect;
    const auto count = static_cast<int64_t>(window.size());
    float* inverse32 = host<float>(s.inverse32);
    parallel_for(s.n_velocity * count, threads, NARROW_NODES, [&](int64_t t, int32_t) {
        const int64_t at = (t / count * nodes + window[static_cast<std::size_t>(t % count)]) * gg;
        std::copy(s.inverse.begin() + at, s.inverse.begin() + at + gg, inverse32 + at);
    });
    std::copy(s.inverse_outside.begin(), s.inverse_outside.end(), host<float>(s.inverse_outside32));
}

void dispatch_pixels(Batch& batch, const MetalSlab& s, MTL::ComputePipelineState* pipe) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    e->setComputePipelineState(pipe);
    e->dispatchThreads(
        MTL::Size(static_cast<NS::UInteger>(s.box_y), static_cast<NS::UInteger>(s.box_x), 1),
        MTL::Size(PIXEL_GROUP_X, PIXEL_GROUP_Y, 1));
}

void encode_transform(Batch& batch, const MetalSlab& s, int32_t lane) {
    VkFFTLaunchParams launch{};
    launch.commandBuffer = batch.buffer();
    launch.commandEncoder = batch.encoder();
    if (VkFFTAppend(&s.fft[lane]->app, FFT_FORWARD, &launch) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    }
    if (s.fft[lane]->convolution) {
        return; // the product and the inverse ran in the append
    }
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, 0);
    const auto fields = static_cast<uint32_t>(s.n_ground);
    e->setComputePipelineState(s.kernels->multiply.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.kernel.get(), 0, 1);
    e->setBuffer(s.box[lane].get(), 0, 2);
    e->setBytes(&fields, sizeof(fields), 3);
    e->dispatchThreads(
        MTL::Size(static_cast<NS::UInteger>(s.half), static_cast<NS::UInteger>(s.box_x), 1),
        MTL::Size(MULTIPLY_GROUP_X, MULTIPLY_GROUP_Y, 1));
    if (VkFFTAppend(&s.fft[lane]->app, FFT_INVERSE, &launch) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    }
}

namespace {

// encode_operator with the pump's scale (index 9) bound by the caller.
void encode_scaled_operator(Batch& batch, const MetalSlab& s, int64_t v, MTL::Buffer* y,
                            std::size_t y_at, MTL::Buffer* stored, std::size_t stored_at,
                            MTL::Buffer* out, std::size_t out_at, int32_t lane) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v);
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
    dispatch_pixels(batch, s, s.kernels->pump.get());
    encode_transform(batch, s, lane);
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.packed_of.get(), 0, 1);
    e->setBuffer(stored, stored_at, 2);
    e->setBuffer(s.box[lane].get(), 0, 3);
    e->setBuffer(out, out_at, 4);
    e->setBytes(&subtract, sizeof(subtract), 5);
    dispatch_pixels(batch, s, s.kernels->drain.get());
}

} // namespace

void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, MTL::Buffer* y, std::size_t y_at,
                     float scale, MTL::Buffer* stored, std::size_t stored_at, MTL::Buffer* out,
                     std::size_t out_at, int32_t lane) {
    batch.encoder()->setBytes(&scale, sizeof(scale), 9);
    encode_scaled_operator(batch, s, v, y, y_at, stored, stored_at, out, out_at, lane);
}

void encode_operator(Batch& batch, const MetalSlab& s, int64_t v, MTL::Buffer* y, std::size_t y_at,
                     MTL::Buffer* scale, std::size_t scale_at, MTL::Buffer* stored,
                     std::size_t stored_at, MTL::Buffer* out, std::size_t out_at, int32_t lane) {
    batch.encoder()->setBuffer(scale, scale_at, 9);
    encode_scaled_operator(batch, s, v, y, y_at, stored, stored_at, out, out_at, lane);
}

void encode_precondition(Batch& batch, const MetalSlab& s, int64_t v, MTL::Buffer* y,
                         MTL::Buffer* delta, std::size_t delta_at) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, v);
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

extern "C" AK_EXPORT ak_status ak_slab_set_tables(ak_slab slab, const double* generator) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = set_generator(*found, generator);
        if (status == AK_OK) {
            std::copy(found->generator.begin(), found->generator.end(),
                      host<float>(found->generator32));
            found->drives.clear(); // formed again from the new S by the next solve
            found->drives_thermal.clear();
        }
        return status;
    } catch (...) { // std::bad_alloc, or std::system_error from the lock
        return AK_E_MEMORY;
    }
}
