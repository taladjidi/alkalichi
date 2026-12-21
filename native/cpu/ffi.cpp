// XLA FFI handlers alkalichi_cpu_table (N4) and alkalichi_cpu_table_jvp (N5): ak_table as one
// jax.ffi.ffi_call on the CPU platform; alkalichi_cpu_pumping: pumping_nodes (pumping.h).
#include <algorithm>
#include <cstdint>
#include <exception>
#include <new>
#include <string>

#include "alkalichi/backend.h"
#include "pool.h"
#include "pumping.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

ffi::Error check_shapes(const ffi::Buffer<ffi::F64>& theta, const ffi::Buffer<ffi::F64>& weight,
                        const ffi::Buffer<ffi::F64>& rabi, ffi::ResultBuffer<ffi::F64> chi,
                        ffi::ResultBuffer<ffi::F64> slope, ffi::ResultBuffer<ffi::F64> cubic,
                        ffi::ResultBuffer<ffi::S32> status) {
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

// dtheta [D,V,6], dchi [D,N,2], dslope [D,2], dcubic [D,2] against theta [V,6] and rabi [N].
ffi::Error
check_tangent_shapes(const ffi::Buffer<ffi::F64>& theta, const ffi::Buffer<ffi::F64>& rabi,
                     const ffi::Buffer<ffi::F64>& dtheta, ffi::ResultBuffer<ffi::F64> dchi,
                     ffi::ResultBuffer<ffi::F64> dslope, ffi::ResultBuffer<ffi::F64> dcubic) {
    const auto t = theta.dimensions();
    const auto r = rabi.dimensions();
    const auto dt = dtheta.dimensions();
    const auto dc = dchi->dimensions();
    const auto ds = dslope->dimensions();
    const auto du = dcubic->dimensions();
    if (dt.size() != 3 || dt[1] != t[0] || dt[2] != AK_TERMS || dc.size() != 3 || dc[0] != dt[0] ||
        dc[1] != r[0] || dc[2] != AK_COMPLEX_PARTS || ds.size() != 2 || ds[0] != dt[0] ||
        ds[1] != AK_COMPLEX_PARTS || du.size() != 2 || du[0] != dt[0] ||
        du[1] != AK_COMPLEX_PARTS) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "alkalichi_cpu_table_jvp: expected dtheta [D,V,6], dchi [D,N,2], "
                          "dslope [D,2], dcubic [D,2]");
    } else {
        return ffi::Error::Success();
    }
}

// Every thread of the pool, the requested precision, the ABI default cond_max (0 = 1e8).
ak_context host_context(int32_t precision) {
    return ak_context{nullptr, AK_HOST, Pool::max_threads(), static_cast<ak_precision>(precision),
                      0.0};
}

ffi::Error table_error(ak_status code) {
    if (code != AK_OK) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "ak_table failed with status " + std::to_string(code));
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
        const ak_context context = host_context(precision);
        return table_error(ak_table(
            plan, &context, theta.dimensions()[0], theta.typed_data(), weight.typed_data(), 0,
            nullptr, rabi.dimensions()[0], rabi.typed_data(), chi->typed_data(), nullptr,
            slope->typed_data(), cubic->typed_data(), nullptr, nullptr, status->typed_data()));
    }
}

ffi::Error table_jvp_impl(ffi::Buffer<ffi::F64> theta, ffi::Buffer<ffi::F64> weight,
                          ffi::Buffer<ffi::F64> rabi, ffi::Buffer<ffi::F64> dtheta,
                          ffi::ResultBuffer<ffi::F64> chi, ffi::ResultBuffer<ffi::F64> slope,
                          ffi::ResultBuffer<ffi::F64> cubic, ffi::ResultBuffer<ffi::S32> status,
                          ffi::ResultBuffer<ffi::F64> dchi, ffi::ResultBuffer<ffi::F64> dslope,
                          ffi::ResultBuffer<ffi::F64> dcubic, int64_t plan, int32_t precision) {
    ffi::Error shapes = check_shapes(theta, weight, rabi, chi, slope, cubic, status);
    if (shapes.failure()) {
        return shapes;
    }
    ffi::Error tangents = check_tangent_shapes(theta, rabi, dtheta, dchi, dslope, dcubic);
    if (tangents.failure()) {
        return tangents;
    }
    const ak_context context = host_context(precision);
    return table_error(ak_table(
        plan, &context, theta.dimensions()[0], theta.typed_data(), weight.typed_data(),
        static_cast<int32_t>(dtheta.dimensions()[0]), dtheta.typed_data(), rabi.dimensions()[0],
        rabi.typed_data(), chi->typed_data(), dchi->typed_data(), slope->typed_data(),
        cubic->typed_data(), dslope->typed_data(), dcubic->typed_data(), status->typed_data()));
}

// True if every mode value is a PumpingMode (0, 1 or 2).
bool valid_modes(const ffi::Buffer<ffi::S32>& mode) {
    const int32_t* values = mode.typed_data();
    return std::all_of(values, values + mode.element_count(), [](int32_t m) {
        return m >= static_cast<int32_t>(PumpingMode::Corrected) &&
               m <= static_cast<int32_t>(PumpingMode::Skip);
    });
}

// factors [V, F], rows_o [n_o, R] (the column-major R x n_o rows), rabi [N, L], mode [N, V],
// generator [N, V, k, k], rows [N, V, R, k], growth [N, V] with R = 2 (L + 1) and F =
// pumping_factor_size(n_o, k, L): the shape of pumping_nodes, or an error.
ffi::Error pumping_shape(const ffi::Buffer<ffi::F64>& factors, const ffi::Buffer<ffi::F64>& rows_o,
                         const ffi::Buffer<ffi::F64>& rabi, const ffi::Buffer<ffi::S32>& mode,
                         ffi::ResultBuffer<ffi::F64> generator, ffi::ResultBuffer<ffi::F64> rows,
                         ffi::ResultBuffer<ffi::F64> growth, PumpingShape& shape) {
    const auto f = factors.dimensions();
    const auto o = rows_o.dimensions();
    const auto r = rabi.dimensions();
    const auto m = mode.dimensions();
    const auto g = generator->dimensions();
    const auto w = rows->dimensions();
    const auto t = growth->dimensions();
    const bool ranks = f.size() == 2 && o.size() == 2 && r.size() == 2 && m.size() == 2 &&
                       g.size() == 4 && w.size() == 4 && t.size() == 2 && r[1] > 0;
    if (ranks) {
        shape = PumpingShape{static_cast<int32_t>(o[0]), static_cast<int32_t>(g[2]),
                             static_cast<int32_t>(r[1]), f[0], r[0]};
    } else {
        shape = PumpingShape{};
    }
    const int64_t n_rows = 2 * (shape.n_lines + 1);
    if (!ranks || o[1] != n_rows ||
        f[1] != pumping_factor_size(shape.n_o, shape.k, shape.n_lines) || m[0] != r[0] ||
        m[1] != f[0] || g[0] != r[0] || g[1] != f[0] || g[3] != g[2] || w[0] != r[0] ||
        w[1] != f[0] || w[2] != n_rows || w[3] != g[2] || t[0] != r[0] || t[1] != f[0]) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "alkalichi_cpu_pumping: expected factors [V,F], rows_o [n_o,2(L+1)], "
                          "rabi [N,L], mode [N,V], generator [N,V,k,k], rows [N,V,2(L+1),k], "
                          "growth [N,V]");
    } else if (!valid_modes(mode)) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "alkalichi_cpu_pumping: mode must be 0, 1 or 2");
    } else {
        return ffi::Error::Success();
    }
}

// pumping_nodes on one thread per physical core.
ffi::Error pumping_impl(ffi::Buffer<ffi::F64> factors, ffi::Buffer<ffi::F64> rows_o,
                        ffi::Buffer<ffi::F64> rabi, ffi::Buffer<ffi::S32> mode,
                        ffi::ResultBuffer<ffi::F64> generator, ffi::ResultBuffer<ffi::F64> rows,
                        ffi::ResultBuffer<ffi::F64> growth) {
    PumpingShape shape;
    ffi::Error error = pumping_shape(factors, rows_o, rabi, mode, generator, rows, growth, shape);
    const ak_lapack* lapack = lapack_routines();
    if (error.failure()) {
        return error;
    } else if (lapack == nullptr) {
        return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                          "alkalichi_cpu_pumping: LAPACK routines are not bound");
    } else {
        try {
            const int64_t item =
                pumping_nodes(shape, factors.typed_data(), rows_o.typed_data(), rabi.typed_data(),
                              mode.typed_data(), generator->typed_data(), rows->typed_data(),
                              growth->typed_data(), *lapack, Pool::physical_cores());
            if (item >= 0) {
                return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                                  "alkalichi_cpu_pumping: zero pivot in S_O or K at item " +
                                      std::to_string(item));
            } else {
                return ffi::Error::Success();
            }
        } catch (const std::bad_alloc&) {
            return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                              "alkalichi_cpu_pumping: out of memory");
        } catch (const std::exception& e) {
            return ffi::Error(ffi::ErrorCode::kInternal, e.what());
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
XLA_FFI_DEFINE_HANDLER_SYMBOL(alkalichi_cpu_table_jvp, table_jvp_impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Attr<int64_t>("plan")
                                  .Attr<int32_t>("precision"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(alkalichi_cpu_pumping, pumping_impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>());
#pragma GCC visibility pop
