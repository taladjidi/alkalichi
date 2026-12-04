// Tier-2 plane slab operator on the Apple GPU (ak_slab_create, _destroy, _prepare, _interpolation,
// _apply of alkalichi/metal.h): the device, the kernels, the registry, the float32 tables, the
// VkFFT transform of the box. The only translation unit that includes vkFFT.h, which holds
// metal-cpp's implementation (NS_PRIVATE_IMPLEMENTATION and the like).
// vkFFT.h first: it defines the metal-cpp implementation macros before Metal.hpp is included.
#include <vkFFT.h>

#include "slab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <thread>

#include "checks.h"
#include "export.h"
#include "kernels_source.h"
#include "pool.h"
#include "slab_fine.h"
#include "slab_pixel.h"

namespace {

constexpr int FFT_FORWARD = -1, FFT_INVERSE = 1; // VkFFTAppend directions
constexpr uint64_t COALESCED_BYTES = 16;     // VkFFT coalescedMemory: 32 or 64 split an axis of the
                                             // 1125^2 box (2026-12-03-metal-kernels.md)
constexpr int64_t LOOKUP_ROWS = 16;          // window rows per pool chunk of the node lookup
constexpr double MS_PER_S = 1e3;             // GPUStartTime and GPUEndTime are in s
constexpr std::size_t MIN_BUFFER_BYTES = 16; // least bytes of a buffer: none is made empty
constexpr uint32_t MULTIPLY_GROUP_X = 64, MULTIPLY_GROUP_Y = 4; // threads of a multiply group

std::mutex g_registry;
std::vector<std::shared_ptr<MetalSlab>> g_slabs;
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
    } else {
        // compile its pipeline below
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

// The defines slab.metal takes from the host: its one definition of each value is slab.h's or
// slab_fine.h's.
std::string kernel_prelude(int64_t g) {
    return "#define G " + std::to_string(g) + "\n#define SWEEP_THREADS " +
           std::to_string(SWEEP_THREADS) + "u\n#define SWEEP_CHUNK " + std::to_string(SWEEP_CHUNK) +
           "u\n#define FINE_TAPS " + std::to_string(FINE_TAPS) + "\n#define FINE_FIRST " +
           std::to_string(FINE_FIRST) + "\n";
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
    } else {
        // make the pipelines below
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
        for (int32_t b = 0; b < DOT_BLOCK; ++b) {
            const std::string name = "dots_" + std::to_string(b + 1);
            k->dots[b] = Owned(pipeline(device, l, name.c_str()));
        }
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

// packed_of[x][j] = packed index of box pixel (x, j), -1 off the mask segment of row x.
std::vector<int32_t> packed_indices(const SlabTables& s) {
    std::vector<int32_t> packed(static_cast<std::size_t>(s.box_x * s.box_y), -1);
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end; ++j) {
            packed[static_cast<std::size_t>(x * s.box_y + j)] =
                static_cast<int32_t>(span.packed + j - span.start);
        }
    }
    return packed;
}

template <class T> Buffer float_copy(MTL::Device* device, const std::vector<T>& values) {
    Buffer b = shared_buffer(device, values.size() * sizeof(float));
    std::copy(values.begin(), values.end(), host<float>(b));
    return b;
}

// The transport slab's medium (slab.h): rate -lambda, S = S0 = 0.
struct TransportMedium {
    std::vector<double> zeros;
    ak_slab_medium medium;
    TransportMedium(const ak_slab_medium& m, double lambda)
        : zeros(static_cast<std::size_t>(m.n_nodes) * m.n_velocity * m.n_ground * m.n_ground, 0.0),
          medium(m) {
        medium.rate = -lambda;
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
    s.weight = float_copy(s.device, s.multiplier);
    s.generator32 = float_copy(s.device, s.generator);
    s.outside32 = float_copy(s.device, s.outside);
    const int64_t count = s.window_x * s.window_y;
    s.node_index = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(int32_t));
    s.node_weight = shared_buffer(s.device, static_cast<std::size_t>(count) * sizeof(float));
    s.inverse32 = shared_buffer(s.device, s.generator.size() * sizeof(float));
    s.inverse_outside32 = shared_buffer(s.device, s.outside.size() * sizeof(float));
    make_lane(s, 0); // apply, dwell_time and a one-lane solve
    s.transport_scale = s.rate > 0.0 ? std::exp2(std::round(std::log2(s.rate))) : 1.0;
    const TransportMedium transport(medium, s.transport_scale);
    const ak_metal_cpu& c = cpu();
    const ak_status made = c.create(&transport.medium, &s.transport);
    if (made != AK_OK) {
        throw Failure{made};
    } else {
        // prepared once: no intensity dependence
    }
    const std::vector<double> dark(static_cast<std::size_t>(s.window_x * s.window_y), 0.0);
    const ak_context ctx{nullptr, AK_HOST, 1, AK_F64, 0.0};
    const ak_status prepared = c.prepare(s.transport, &ctx, 0.0, dark.data());
    if (prepared != AK_OK) {
        throw Failure{prepared};
    } else {
        // M = 1
    }
}

ak_status check_apply(const MetalSlab& s, int32_t velocity, const double* y, const double* out,
                      const double* stage_ms) {
    if (y == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    if (!aligned(y) || !aligned(out) || !aligned(stage_ms)) {
        return AK_E_ALIGN;
    }
    if (velocity < 0 || velocity >= s.n_velocity) {
        return AK_E_SHAPE;
    }
    return s.prepared ? AK_OK : AK_E_PLAN;
}

// out = A M y through float32: y narrowed, the operator, out widened.
void apply(const MetalSlab& s, int32_t velocity, const double* y, double* out, double* stage_ms) {
    const auto n = static_cast<std::size_t>(s.n_ground * s.pixels);
    Buffer narrow = shared_buffer(s.device, n * sizeof(float));
    Buffer stored = shared_buffer(s.device, n * sizeof(float));
    std::copy(y, y + n, host<float>(narrow));
    Batch batch(s);
    encode_operator(batch, s, velocity, narrow.get(), 0, 1.0f, stored.get(), 0, narrow.get(), 0, 0);
    const double ms = batch.run();
    const float* result = host<float>(narrow);
    std::copy(result, result + n, out);
    if (stage_ms != nullptr) {
        stage_ms[0] = ms;
        std::fill(stage_ms + 1, stage_ms + AK_SLAB_STAGES, 0.0);
    } else {
        // the caller does not want the stage times
    }
}

} // namespace

// A VkFFT application on the box: g real fields of Bx x By, transformed in place.
struct Transform {
    VkFFTApplication app{};
    MTL::Buffer* buffer = nullptr; // VkFFT keeps the address of this pointer and of `bytes`
    uint64_t bytes = 0;
    bool made = false;
    Transform() = default;
    Transform(const Transform&) = delete;
    Transform& operator=(const Transform&) = delete;
    ~Transform() {
        if (made) {
            deleteVkFFT(&app);
        } else {
            // never initialised
        }
    }
};

namespace {

void make_transform(MetalSlab& s, int32_t lane) {
    s.fft[lane] = std::make_unique<Transform>();
    Transform& t = *s.fft[lane];
    t.buffer = s.box[lane].get();
    t.bytes = t.buffer->length();
    VkFFTConfiguration config{};
    config.FFTdim = 2;
    config.size[0] = static_cast<uint64_t>(s.box_y); // contiguous axis
    config.size[1] = static_cast<uint64_t>(s.box_x);
    config.numberBatches = static_cast<uint64_t>(s.n_ground);
    config.performR2C = 1; // in place: rows padded to 2 (By / 2 + 1) floats
    config.device = s.device;
    config.queue = s.queue;
    config.buffer = &t.buffer;
    config.bufferSize = &t.bytes;
    config.normalize = 0; // the multiplier holds 1 / (Bx By)
    config.coalescedMemory = COALESCED_BYTES;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const VkFFTResult result = initializeVkFFT(&t.app, config);
    pool->release();
    if (result != VKFFT_SUCCESS) {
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
    } else {
        // made by an earlier solve
    }
}

MetalSlab::~MetalSlab() {
    const ak_metal_cpu* c = g_cpu_set ? &g_cpu : nullptr;
    if (c != nullptr && transport >= 0) {
        c->destroy(transport); // a failure leaves only that CPU slab behind
    } else {
        // never made
    }
}

Batch::Batch(const MetalSlab& s) : pool_(NS::AutoreleasePool::alloc()->init()) {
    buffer_ = s.queue->commandBuffer();
    encoder_ = buffer_ != nullptr ? buffer_->computeCommandEncoder() : nullptr;
    if (encoder_ == nullptr) {
        pool_->release();
        throw Failure{AK_E_DEVICE};
    } else {
        // ready to encode
    }
}

Batch::~Batch() {
    if (!ended_) {
        encoder_->endEncoding();
    } else {
        // committed by run
    }
    pool_->release();
}

double gpu_ms(MTL::CommandBuffer* buffer) {
    buffer->waitUntilCompleted();
    if (buffer->status() != MTL::CommandBufferStatusCompleted) {
        throw Failure{AK_E_DEVICE};
    } else {
        return (buffer->GPUEndTime() - buffer->GPUStartTime()) * MS_PER_S;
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

std::shared_ptr<MetalSlab> find_slab(ak_slab id) {
    std::lock_guard<std::mutex> lock(g_registry);
    const bool known = id >= 0 && static_cast<std::size_t>(id) < g_slabs.size();
    return known ? g_slabs[static_cast<std::size_t>(id)] : nullptr;
}

ak_status check_host_context(const ak_context* ctx) {
    if (ctx == nullptr) {
        return AK_E_ARG;
    }
    if (ctx->precision != AK_F64) {
        return AK_E_SHAPE;
    }
    return ctx->memory == AK_HOST ? AK_OK : AK_E_DEVICE;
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
            static_cast<uint32_t>(v),          static_cast<float>(s.rate)};
}

// The node lookup of window row x: index and weight on the host (float64) and the device.
void lookup_row(MetalSlab& s, const double* intensity, int64_t x) {
    int32_t* device_index = host<int32_t>(s.node_index);
    float* device_weight = host<float>(s.node_weight);
    for (int64_t w = x * s.window_y; w < (x + 1) * s.window_y; ++w) {
        const auto k = static_cast<std::size_t>(w);
        node_lookup(s.nodes.data(), s.n_nodes, intensity[w], s.host_index[k], s.host_weight[k]);
        device_index[w] = s.host_index[k];
        device_weight[w] = static_cast<float>(s.host_weight[k]);
    }
}

void prepare(MetalSlab& s, const ak_context& ctx, double tau, const double* intensity) {
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    s.prepared = false; // until the interpolation and the inverses are ready
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.host_index.resize(count);
    s.host_weight.resize(count);
    parallel_for(s.window_x, threads, LOOKUP_ROWS,
                 [&s, intensity](int64_t x, int32_t) { lookup_row(s, intensity, x); });
    invert_tables(s, tau, threads);
    std::copy(s.inverse.begin(), s.inverse.end(), host<float>(s.inverse32));
    std::copy(s.inverse_outside.begin(), s.inverse_outside.end(), host<float>(s.inverse_outside32));
    s.prepared = true;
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
    } else {
        // the multiplier below
    }
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const Geo geo = geometry(s, 0);
    const auto fields = static_cast<uint32_t>(s.n_ground);
    e->setComputePipelineState(s.kernels->multiply.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(s.weight.get(), 0, 1);
    e->setBuffer(s.box[lane].get(), 0, 2);
    e->setBytes(&fields, sizeof(fields), 3);
    e->dispatchThreads(
        MTL::Size(static_cast<NS::UInteger>(s.half), static_cast<NS::UInteger>(s.box_x), 1),
        MTL::Size(MULTIPLY_GROUP_X, MULTIPLY_GROUP_Y, 1));
    if (VkFFTAppend(&s.fft[lane]->app, FFT_INVERSE, &launch) != VKFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    } else {
        // the box holds the convolution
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
        const ak_status status = build_tables(*medium, *slab);
        if (status != AK_OK) {
            return status;
        }
        build_device(*slab, *medium);
        std::lock_guard<std::mutex> lock(g_registry);
        g_slabs.push_back(std::move(slab));
        *out = static_cast<ak_slab>(g_slabs.size() - 1);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_destroy(ak_slab slab) {
    try {
        std::lock_guard<std::mutex> lock(g_registry);
        const bool known = slab >= 0 && static_cast<std::size_t>(slab) < g_slabs.size() &&
                           g_slabs[static_cast<std::size_t>(slab)] != nullptr;
        if (!known) {
            return AK_E_PLAN;
        }
        g_slabs[static_cast<std::size_t>(slab)].reset(); // freed once no call holds it
        return AK_OK;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_prepare(ak_slab slab, const ak_context* ctx, double tau,
                                               const double* intensity) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_host_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        if (intensity == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(intensity)) {
            return AK_E_ALIGN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        prepare(*found, *ctx, tau, intensity);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_interpolation(ak_slab slab, int32_t* node_index,
                                                     double* node_weight) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        if (node_index == nullptr || node_weight == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(node_index) || !aligned(node_weight)) {
            return AK_E_ALIGN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        if (!found->prepared) {
            return AK_E_PLAN;
        }
        std::copy(found->host_index.begin(), found->host_index.end(), node_index);
        std::copy(found->host_weight.begin(), found->host_weight.end(), node_weight);
        return AK_OK;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_apply(ak_slab slab, const ak_context* ctx, int32_t velocity,
                                             const double* y, double* out, double* stage_ms) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_host_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = check_apply(*found, velocity, y, out, stage_ms);
        if (status != AK_OK) {
            return status;
        }
        apply(*found, velocity, y, out, stage_ms);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}
