// Host side of the pruned convolution of a plane slab's box (lit_fft.metal): the kernels of a box
// size, the tables they read and their dispatches.
#include "lit_fft.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <numbers>
#include <string>
#include <utility>

#include "kernels_source.h"

namespace {

constexpr int64_t LIT_THREADS = 256; // of a group: the fastest of 64 to 512 at 1080^2 and 2160^2
                                     // (M3 Max)
constexpr int RADIX_MAX = RADICES[0];
constexpr int64_t COMPLEX_BYTES = 2 * sizeof(float);
constexpr int64_t THREADGROUP_ALIGNMENT = 16; // bytes: "Threadgroup memory length alignment" of
                                              // Apple's Metal feature set tables
// Lines of a group, as shifts (plan_axis max_shift), the fastest at 1080^2: rows alone, columns by
// two.
constexpr int ROW_SHIFT = 0, COLUMN_SHIFT = 1;

struct Root {
    double re, im;
};

// exp(-2 pi i k / n).
Root root(int64_t k, int64_t n) {
    const double angle = -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
    return {std::cos(angle), std::sin(angle)};
}

// x as a Metal float32 literal, by its bits: printf's decimal point follows the locale.
std::string float_literal(double x) {
    return "as_type<float>(" + std::to_string(std::bit_cast<std::uint32_t>(static_cast<float>(x))) +
           "u)";
}

// lit_fft.metal's ROOTS_TABLE: [n][k] for the radices, 0 where k >= n.
std::string roots_table() {
    std::string table = "{";
    for (int n = 0; n <= RADIX_MAX; ++n) {
        table += "{";
        for (int k = 0; k < RADIX_MAX; ++k) {
            const Root w = k < n ? root(k, n) : Root{0.0, 0.0};
            table += "float2(" + float_literal(w.re) + ", " + float_literal(w.im) + "),";
        }
        table += "},";
    }
    return table + "}";
}

// The defines of one axis: its points, lines a group and radices.
std::string axis_prelude(const std::string& name, const LitAxis& axis) {
    std::string radices = std::to_string(axis.radix[0]);
    for (int s = 1; s < axis.stages; ++s) {
        radices += ", " + std::to_string(axis.radix[s]);
    }
    return "#define " + name + "_N " + std::to_string(axis.n) + "\n#define " + name + "_LINES " +
           std::to_string(1 << axis.shift) + "\n#define " + name + "_RADICES " + radices + "\n";
}

std::shared_ptr<const LitKernels> compile(MTL::Device* device, const LitAxis& row,
                                          const LitAxis& column) {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    auto k = std::make_shared<LitKernels>();
    try {
        const Owned<MTL::Library> library = compile_library(
            device,
            axis_prelude("ROW", row) + axis_prelude("COLUMN", column) + "#define LIT_THREADS " +
                std::to_string(LIT_THREADS) + "\n#define RADIX_MAX " + std::to_string(RADIX_MAX) +
                "\n#define ROOTS_TABLE " + roots_table() + "\n" + ALKALICHI_METAL_LIT_KERNELS);
        k->rows_forward = Owned(pipeline(device, library.get(), "rows_forward"));
        k->columns = Owned(pipeline(device, library.get(), "columns"));
        k->rows_back = Owned(pipeline(device, library.get(), "rows_back"));
    } catch (...) {
        pool->release();
        throw;
    }
    pool->release();
    return k;
}

// The kernels of a box size, compiled once per process.
std::shared_ptr<const LitKernels> kernels_for(MTL::Device* device, const LitAxis& row,
                                              const LitAxis& column) {
    static std::mutex lock;
    static std::map<std::pair<int, int>, std::shared_ptr<const LitKernels>> compiled;
    std::lock_guard<std::mutex> hold(lock);
    std::shared_ptr<const LitKernels>& kept = compiled[{column.n, row.n}];
    if (kept == nullptr) {
        kept = compile(device, row, column);
    }
    return kept;
}

Buffer roots(MTL::Device* device, int64_t n) {
    Buffer b = shared_buffer(device, static_cast<std::size_t>(n * COMPLEX_BYTES));
    float* out = host<float>(b);
    for (int64_t k = 0; k < n; ++k) {
        const Root w = root(k, n);
        out[2 * k] = static_cast<float>(w.re);
        out[2 * k + 1] = static_cast<float>(w.im);
    }
    return b;
}

// One pass over the `count` lines of each field along `axis`; the kernel's buffers 0 and 3, the
// range and the box, are bound.
void encode_pass(MTL::ComputeCommandEncoder* e, MTL::ComputePipelineState* pipe,
                 const LitAxis& axis, const Buffer& axis_roots, const Buffer& operand,
                 int64_t count, int64_t fields) {
    const int64_t lines = int64_t{1} << axis.shift;
    const int64_t bytes = (axis.n * lines * COMPLEX_BYTES + THREADGROUP_ALIGNMENT - 1) /
                          THREADGROUP_ALIGNMENT * THREADGROUP_ALIGNMENT;
    e->setComputePipelineState(pipe);
    e->setBuffer(axis_roots.get(), 0, 1);
    e->setBuffer(operand.get(), 0, 2);
    e->setThreadgroupMemoryLength(static_cast<NS::UInteger>(bytes), 0);
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>((count + lines - 1) / lines),
                                      static_cast<NS::UInteger>(fields), 1),
                            MTL::Size(LIT_THREADS, 1, 1));
}

} // namespace

std::unique_ptr<LitConvolution> make_lit_convolution(const MetalSlab& s) {
    const auto memory = static_cast<int64_t>(s.device->maxThreadgroupMemoryLength());
    const std::optional<LitAxis> row = plan_axis(s.box_y, ROW_SHIFT, COMPLEX_BYTES, memory);
    const std::optional<LitAxis> column = plan_axis(s.box_x, COLUMN_SHIFT, COMPLEX_BYTES, memory);
    if (!row || !column) {
        return nullptr;
    }
    auto lit = std::make_unique<LitConvolution>();
    lit->row = *row;
    lit->column = *column;
    lit->kernels = kernels_for(s.device, *row, *column);
    const LitRows rows = rows_of(s);
    lit->range = {rows.first, static_cast<int32_t>(rows.spans.size())};
    lit->spans = shared_buffer(s.device, rows.spans.size() * sizeof(LitSpan));
    std::copy(rows.spans.begin(), rows.spans.end(), host<LitSpan>(lit->spans));
    lit->row_roots = roots(s.device, s.box_y);
    lit->column_roots = roots(s.device, s.box_x);
    return lit;
}

void encode_lit_convolution(Batch& batch, const MetalSlab& s, int32_t lane) {
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const LitConvolution& lit = *s.lit;
    const int64_t fields = box_fields(s);
    e->setBytes(&lit.range, sizeof(lit.range), 0);
    e->setBuffer(s.box[lane].get(), 0, 3);
    encode_pass(e, lit.kernels->rows_forward.get(), lit.row, lit.row_roots, lit.spans,
                lit.range.rows, fields);
    encode_pass(e, lit.kernels->columns.get(), lit.column, lit.column_roots, s.multiplier32,
                s.box_y, fields);
    encode_pass(e, lit.kernels->rows_back.get(), lit.row, lit.row_roots, lit.spans, lit.range.rows,
                fields);
}
