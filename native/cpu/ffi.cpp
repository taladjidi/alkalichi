// XLA FFI handler alkalichi_cpu_table: ak_table as one jax.ffi.ffi_call on the CPU platform (N4).
#include <cstdint>
#include <string>
#include <thread>

#include "alkalichi/backend.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

ffi::Error check_shapes(const ffi::Buffer<ffi::F64>& theta, const ffi::Buffer<ffi::F64>& weight,
                        const ffi::Buffer<ffi::F64>& rabi, const ffi::ResultBuffer<ffi::F64>& chi,
                        const ffi::ResultBuffer<ffi::F64>& slope,
                        const ffi::ResultBuffer<ffi::F64>& cubic,
                        const ffi::ResultBuffer<ffi::S32>& status) {
    const auto t = theta.dimensions();
    const auto w = weight.dimensions();
    const auto r = rabi.dimensions();
    const auto c = chi->dimensions();
    const auto s = status->dimensions();
    const auto sl = slope->dimensions();
    const auto cu = cubic->dimensions();
    if (t.size() != 2 || t[1] != AK_TERMS || w.size() != 1 || w[0] != t[0] || r.size() != 1 ||
        c.size() != 2 || c[0] != r[0] || c[1] != AK_COMPLEX_PARTS || s.size() != 1 ||
        s[0] != t[0] || sl.size() != 1 || sl[0] != AK_COMPLEX_PARTS || cu.size() != 1 ||
        cu[0] != AK_COMPLEX_PARTS) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "alkalichi_cpu_table: expected theta [V,6], weight [V], rabi [N], chi "
                          "[N,2], slope [2], cubic [2], status [V]");
    } else {
        return ffi::Error::Success();
    }
}

ffi::Error table_impl(ffi::Buffer<ffi::F64> theta, ffi::Buffer<ffi::F64> weight,
                      ffi::Buffer<ffi::F64> rabi, ffi::ResultBuffer<ffi::F64> chi,
                      ffi::ResultBuffer<ffi::F64> slope, ffi::ResultBuffer<ffi::F64> cubic,
                      ffi::ResultBuffer<ffi::S32> status, int64_t plan, int32_t precision) {
    ffi::Error shapes = check_shapes(theta, weight, rabi, chi, slope, cubic, status);
    if (shapes.failure()) {
        return shapes;
    } else {
        const ak_context context{nullptr, AK_HOST,
                                 static_cast<int32_t>(std::thread::hardware_concurrency()),
                                 static_cast<ak_precision>(precision), 0.0};
        const ak_status code = ak_table(
            plan, &context, theta.dimensions()[0], theta.typed_data(), weight.typed_data(), 0,
            nullptr, rabi.dimensions()[0], rabi.typed_data(), chi->typed_data(), nullptr,
            slope->typed_data(), cubic->typed_data(), nullptr, nullptr, status->typed_data());
        if (code != AK_OK) {
            return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                              "ak_table failed with status " + std::to_string(code));
        } else {
            return ffi::Error::Success();
        }
    }
}

} // namespace

// The macro declares the extern "C" function itself and takes no attribute, so AK_EXPORT
// (export.h) cannot apply; the pragma exports it from the hidden-visibility library.
#pragma GCC visibility push(default)
XLA_FFI_DEFINE_HANDLER_SYMBOL(alkalichi_cpu_table, table_impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Attr<int64_t>("plan")
                                  .Attr<int32_t>("precision"));
#pragma GCC visibility pop
