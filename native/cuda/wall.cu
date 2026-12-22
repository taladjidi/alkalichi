// The wall's part of a reduced slab's convolution (wall.h).
#include "wall.h"

#include <vector>

#include "alkalichi/backend.h"
#include "lit_plan.h"

namespace {

// What both kernels read, by value.
struct WallShape {
    int64_t modes, box_x, box_y;
    int first, rows;
};

// row_modes[c][x][b] = sum_y field_c(x, y) modes_y[y][b] over row x's mask segment.
template <class T>
__global__ void project_kernel(WallShape s, int64_t count, const LitSpan* spans, const T* modes_y,
                               const Complex<T>* box, T* row_modes) {
    const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const int64_t b = i % s.modes, line = i / s.modes, r = line % s.rows, c = line / s.rows;
    const int64_t x = s.first + r;
    const LitSpan span = spans[r];
    const Complex<T>* field = box + (c / AK_COMPLEX_PARTS * s.box_x + x) * s.box_y;
    const bool real = c % AK_COMPLEX_PARTS == 0;
    T sum = T(0);
    for (int j = span.x; j < span.y; ++j) {
        const Complex<T> z = field[j];
        sum += modes_y[j * s.modes + b] * (real ? z.x : z.y);
    }
    row_modes[(c * s.box_x + x) * s.modes + b] = sum;
}

// Component c = the block: row_modes <- modes_x C_l modes_x^T row_modes, l = level[c].
template <class T>
__global__ void core_kernel(WallShape s, const int32_t* level, const T* modes_x, const T* cores,
                            T* row_modes) {
    extern __shared__ __align__(16) char bytes[];
    const int64_t q = s.modes, qq = q * q, c = blockIdx.x;
    T *in = reinterpret_cast<T*>(bytes), *out = in + qq;
    const T* core = cores + level[c] * qq * qq;
    T* rows = row_modes + (c * s.box_x + s.first) * q;
    const T* along = modes_x + s.first * q;
    for (int64_t e = threadIdx.x; e < qq; e += blockDim.x) {
        T sum = T(0);
        for (int64_t r = 0; r < s.rows; ++r) {
            sum += along[r * q + e / q] * rows[r * q + e % q];
        }
        in[e] = sum;
    }
    __syncthreads();
    for (int64_t e = threadIdx.x; e < qq; e += blockDim.x) {
        T sum = T(0);
        for (int64_t f = 0; f < qq; ++f) {
            sum += core[e * qq + f] * in[f];
        }
        out[e] = sum;
    }
    __syncthreads();
    for (int64_t e = threadIdx.x; e < s.rows * q; e += blockDim.x) {
        T sum = T(0);
        for (int64_t a = 0; a < q; ++a) {
            sum += along[e / q * q + a] * out[a * q + e % q];
        }
        rows[e] = sum;
    }
}

// A device copy of values in T.
template <class T> Device<T> copy_as(const std::vector<double>& values) {
    const std::vector<T> cast(values.begin(), values.end());
    return device_copy(cast.data(), std::ssize(cast), nullptr);
}

} // namespace

template <class T> Wall<T> make_wall(const SlabTables& s) {
    const ReducedTables& r = s.reduced;
    Wall<T> wall;
    if (r.n_levels == 0) {
        return wall;
    }
    std::vector<double> modes_y(r.wall_y.size()); // [q][By] transposed
    for (int64_t j = 0; j < s.box_y; ++j) {
        for (int64_t b = 0; b < r.n_modes; ++b) {
            modes_y[static_cast<std::size_t>(j * r.n_modes + b)] =
                r.wall_y[static_cast<std::size_t>(b * s.box_y + j)];
        }
    }
    const LitRows lit_rows = rows_of(s);
    wall.modes = r.n_modes;
    wall.components = s.n_ground;
    wall.box_x = s.box_x;
    wall.box_y = s.box_y;
    wall.first = lit_rows.first;
    wall.rows = static_cast<int>(std::ssize(lit_rows.spans));
    wall.spans = device_copy(lit_rows.spans.data(), std::ssize(lit_rows.spans), nullptr);
    wall.level = device_copy(r.level.data(), std::ssize(r.level), nullptr);
    wall.modes_x = copy_as<T>(r.wall_x);
    wall.modes_y = copy_as<T>(modes_y);
    wall.core = copy_as<T>(r.wall_core);
    wall.row_modes = device<T>(s.n_ground * s.box_x * r.n_modes);
    return wall;
}

template <class T>
void project_wall(const Wall<T>& wall, cudaStream_t stream, const Complex<T>* box) {
    const WallShape shape{wall.modes, wall.box_x, wall.box_y, wall.first, wall.rows};
    const int64_t count = wall.components * wall.rows * wall.modes;
    if (count == 0) {
        return; // no pixel
    }
    project_kernel<T><<<blocks(count), THREADS, 0, stream>>>(
        shape, count, wall.spans.get(), wall.modes_y.get(), box, wall.row_modes.get());
    const std::size_t shared = 2 * wall.modes * wall.modes * sizeof(T);
    core_kernel<T><<<static_cast<unsigned>(wall.components), THREADS, shared, stream>>>(
        shape, wall.level.get(), wall.modes_x.get(), wall.core.get(), wall.row_modes.get());
    check_launch();
}

// The instances slab.cu and pixels.cu use.
template Wall<double> make_wall<double>(const SlabTables&);
template Wall<float> make_wall<float>(const SlabTables&);
template void project_wall<double>(const Wall<double>&, cudaStream_t, const double2*);
template void project_wall<float>(const Wall<float>&, cudaStream_t, const float2*);
