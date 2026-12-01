// JAX CPU-platform FFI handler that runs solve8.metal on the GPU.
// Apple silicon has unified memory: page-aligned host buffers are wrapped
// without copy; others are copied in (and the result copied out).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <mutex>
#include <map>
#include <string>
#include <utility>
#include <unistd.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

static constexpr uint32_t N = 8;  // matrix size, must match solve8.metal

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pso;
static std::once_flag g_once;
static std::string g_init_error;
static uint64_t g_nocopy = 0, g_copy = 0;  // buffer-wrapping statistics
static double g_last_gpu_s = 0.0;          // GPU time of the last dispatch
static double g_last_wrap_s = 0.0;         // CPU time wrapping buffers, last call
static double g_last_call_s = 0.0;         // whole handler time, last call

extern "C" void metal_init(const char* source) {
  std::call_once(g_once, [source] {
    g_dev = MTLCreateSystemDefaultDevice();
    g_queue = [g_dev newCommandQueue];
    NSError* err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&err];
    if (!lib) { g_init_error = err.localizedDescription.UTF8String; return; }
    else { g_pso = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"solve8"] error:&err]; }
    if (!g_pso) g_init_error = err.localizedDescription.UTF8String;
    else g_init_error.clear();
  });
}

extern "C" uint64_t metal_nocopy_count() { return g_nocopy; }
extern "C" uint64_t metal_copy_count() { return g_copy; }
extern "C" double metal_last_gpu_s() { return g_last_gpu_s; }
extern "C" double metal_last_wrap_s() { return g_last_wrap_s; }
extern "C" double metal_last_call_s() { return g_last_call_s; }

// shortcut: cache keyed on (ptr, len) never evicts and is unsafe if XLA frees and
// reuses an address for another size; spike-only, to test whether wiring dominates.
static std::map<std::pair<void*, size_t>, id<MTLBuffer>> g_cache;
static bool g_use_cache = false;
extern "C" void metal_set_cache(int on) { g_use_cache = on != 0; g_cache.clear(); }

static id<MTLBuffer> wrap(void* ptr, size_t bytes, bool* copied) {
  const size_t page = (size_t)getpagesize();
  if (((uintptr_t)ptr % page) == 0) {
    *copied = false; ++g_nocopy;
    size_t len = (bytes + page - 1) / page * page;  // length must be a page multiple
    auto key = std::make_pair(ptr, len);
    if (g_use_cache && g_cache.count(key)) return g_cache[key];
    else {
      id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
      if (g_use_cache) g_cache[key] = buf;
      else { /* no caching: buffer released after the call */ }
      return buf;
    }
  } else {
    *copied = true; ++g_copy;
    return [g_dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
  }
}

static ffi::Error Solve8Impl(ffi::Buffer<ffi::C64> A, ffi::Buffer<ffi::C64> b, ffi::ResultBuffer<ffi::C64> x) {
  if (!g_pso) return ffi::Error::Internal("metal_init not called or failed: " + g_init_error);
  else if (b.element_count() % N != 0 || A.element_count() != b.element_count() * N)
    return ffi::Error::InvalidArgument("expected A (..., 8, 8) and b (..., 8)");
  else {
    @autoreleasepool {
      auto t0 = std::chrono::steady_clock::now();
      uint32_t nb = (uint32_t)(b.element_count() / N);
      bool cA, cb, cx;
      id<MTLBuffer> bA = wrap(A.untyped_data(), A.size_bytes(), &cA);
      id<MTLBuffer> bb = wrap(b.untyped_data(), b.size_bytes(), &cb);
      id<MTLBuffer> bx = wrap(x->untyped_data(), x->size_bytes(), &cx);
      g_last_wrap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:g_pso];
      [enc setBuffer:bA offset:0 atIndex:0];
      [enc setBuffer:bb offset:0 atIndex:1];
      [enc setBuffer:bx offset:0 atIndex:2];
      [enc setBytes:&nb length:sizeof(nb) atIndex:3];
      NSUInteger tg = g_pso.maxTotalThreadsPerThreadgroup < 256 ? g_pso.maxTotalThreadsPerThreadgroup : 256;
      [enc dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      g_last_gpu_s = cmd.GPUEndTime - cmd.GPUStartTime;
      g_last_call_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (cmd.status != MTLCommandBufferStatusCompleted) return ffi::Error::Internal("Metal command buffer failed");
      else if (cx) memcpy(x->untyped_data(), bx.contents, x->size_bytes());
      else { /* no-copy output: result already in place */ }
    }
    return ffi::Error::Success();
  }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Solve8, Solve8Impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::C64>>()
                                  .Arg<ffi::Buffer<ffi::C64>>()
                                  .Ret<ffi::Buffer<ffi::C64>>());
