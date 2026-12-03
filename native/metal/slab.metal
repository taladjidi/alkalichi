// float32 Metal kernels of the tier-2 plane slab (native/metal/slab.cpp, solve.cpp): ports of
// native/cuda/pixels.cu and sweeps.cu with the arithmetic of native/cpu/slab_pixel.h, one velocity
// class per dispatch. The host prepends "#define G <g>" (ground states) and compiles this source at
// run time with fast math off. Tables are column-major g x g blocks, class-major
// [V][n_nodes][g][g]. Packed vectors are [g][P]; the box is [G][Bx][row] floats, row = 2 (By / 2 +
// 1), transformed in place by VkFFT (real to complex).
#include <metal_stdlib>
using namespace metal;

#define GG (G * G)

constant uint SWEEP_THREADS = 256; // threads of a sweep group: slab.cpp SWEEP_THREADS
constant uint SWEEP_CHUNK = 8192;  // entries of one float32 partial sum: slab.cpp SWEEP_CHUNK
constant uint SIMD = 32;           // lanes of a SIMD group on Apple GPUs
constant uint DOT_BLOCK = 8;       // vectors per dots dispatch: slab.cpp DOT_BLOCK

struct Geo {
    uint box_x, box_y, row, half_y; // row: floats per padded box row; half_y = By / 2 + 1
    uint window_x, window_y, offset_x, offset_y;
    uint pixels, n_nodes, velocity; // velocity: the class of the dispatch
    float rate;                     // gamma_c, s^-1
};

// Window index of box pixel (x, j), -1 off the window.
inline int window_of(constant Geo& geo, uint x, uint j) {
    const int wx = int(x) - int(geo.offset_x), wy = int(j) - int(geo.offset_y);
    const bool inside = wx >= 0 && wx < int(geo.window_x) && wy >= 0 && wy < int(geo.window_y);
    return inside ? wx * int(geo.window_y) + wy : -1;
}

// out = ((1 - t) A0 + t A1) y, A0 and A1 consecutive column-major blocks (slab_pixel.h
// matvec_between).
inline void matvec_between(device const float* a0, float t, thread const float* y,
                           thread float* out) {
    device const float* a1 = a0 + GG;
    for (int i = 0; i < G; ++i) {
        out[i] = 0.0f;
    }
    for (int j = 0; j < G; ++j) {
        const float y0 = (1.0f - t) * y[j], y1 = t * y[j];
        for (int i = 0; i < G; ++i) {
            out[i] += a0[j * G + i] * y0 + a1[j * G + i] * y1;
        }
    }
}

inline void matvec(device const float* a, thread const float* y, thread float* out) {
    for (int i = 0; i < G; ++i) {
        out[i] = a[i] * y[0];
    }
    for (int j = 1; j < G; ++j) {
        for (int i = 0; i < G; ++i) {
            out[i] += a[j * G + i] * y[j];
        }
    }
}

// x = M y at window pixel w (interpolated node inverses) or off the window (w < 0, M0).
inline void precondition_pixel(constant Geo& geo, device const int* node_index,
                               device const float* node_weight, device const float* inverse,
                               device const float* inverse_outside, int w, thread const float* y,
                               thread float* x) {
    if (w >= 0) {
        const uint node = (geo.velocity * geo.n_nodes + uint(node_index[w])) * GG;
        matvec_between(inverse + node, node_weight[w], y, x);
    } else {
        matvec(inverse_outside + geo.velocity * GG, y, x);
    }
}

// Pass 1 of A M (scale y): stored = x = M (scale y), box = (gamma_c + S) x, zero off the mask.
// Grid (By, Bx).
kernel void pump(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                 device const int* node_index [[buffer(2)]],
                 device const float* node_weight [[buffer(3)]],
                 device const float* inverse [[buffer(4)]],
                 device const float* generator [[buffer(5)]],
                 device const float* inverse_outside [[buffer(6)]],
                 device const float* outside [[buffer(7)]], device const float* y [[buffer(8)]],
                 constant float& scale [[buffer(9)]], device float* stored [[buffer(10)]],
                 device float* box [[buffer(11)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const uint plane = geo.box_x * geo.row;
    device float* field = box + x * geo.row + j;
    const int p = packed_of[x * geo.box_y + j];
    if (p < 0) {
        for (int c = 0; c < G; ++c) {
            field[c * plane] = 0.0f;
        }
        return;
    }
    float yv[G], xv[G], pv[G];
    for (int c = 0; c < G; ++c) {
        yv[c] = scale * y[uint(p) + c * geo.pixels];
    }
    const int w = window_of(geo, x, j);
    precondition_pixel(geo, node_index, node_weight, inverse, inverse_outside, w, yv, xv);
    if (w >= 0) {
        const uint node = (geo.velocity * geo.n_nodes + uint(node_index[w])) * GG;
        matvec_between(generator + node, node_weight[w], xv, pv);
    } else {
        matvec(outside + geo.velocity * GG, xv, pv);
    }
    for (int c = 0; c < G; ++c) {
        stored[uint(p) + c * geo.pixels] = xv[c];
        field[c * plane] = pv[c] + geo.rate * xv[c];
    }
}

// delta = M y on the mask (apply_preconditioner). Grid (By, Bx).
kernel void precondition(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                         device const int* node_index [[buffer(2)]],
                         device const float* node_weight [[buffer(3)]],
                         device const float* inverse [[buffer(4)]],
                         device const float* inverse_outside [[buffer(5)]],
                         device const float* y [[buffer(6)]], device float* delta [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const int p = packed_of[x * geo.box_y + j];
    if (p < 0) {
        return;
    }
    float yv[G], xv[G];
    for (int c = 0; c < G; ++c) {
        yv[c] = y[uint(p) + c * geo.pixels];
    }
    precondition_pixel(geo, node_index, node_weight, inverse, inverse_outside, window_of(geo, x, j),
                       yv, xv);
    for (int c = 0; c < G; ++c) {
        delta[uint(p) + c * geo.pixels] = xv[c];
    }
}

// Pass 3: out = stored - box on the mask (subtract != 0, the operator), or out = box (the
// right-hand side). Grid (By, Bx).
kernel void drain(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                  device const float* stored [[buffer(2)]], device const float* box [[buffer(3)]],
                  device float* out [[buffer(4)]], constant uint& subtract [[buffer(5)]],
                  uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const int p = packed_of[x * geo.box_y + j];
    if (p < 0) {
        return;
    }
    const uint plane = geo.box_x * geo.row;
    device const float* field = box + x * geo.row + j;
    for (int c = 0; c < G; ++c) {
        const uint e = uint(p) + c * geo.pixels;
        const float conv = field[c * plane];
        out[e] = subtract != 0 ? stored[e] - conv : conv;
    }
}

// spectrum *= the real multiplier (times 1 / (Bx By)) in the `fields` fields. Grid (half, Bx).
kernel void multiply(constant Geo& geo [[buffer(0)]], device const float* weight [[buffer(1)]],
                     device float2* spectrum [[buffer(2)]], constant uint& fields [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= geo.half_y || gid.y >= geo.box_x) {
        return;
    }
    const uint i = gid.y * geo.half_y + gid.x;
    const float m = weight[i];
    const uint plane = geo.box_x * geo.half_y;
    for (uint f = 0; f < fields; ++f) {
        spectrum[f * plane + i] *= m;
    }
}

// The drive ((1 - t) S_i + t S_(i+1) - S0) p_th on the window and the mask, zero elsewhere
// (slab_pixel.h drive). Grid (By, Bx).
kernel void drive(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                  device const int* node_index [[buffer(2)]],
                  device const float* node_weight [[buffer(3)]],
                  device const float* generator [[buffer(4)]],
                  device const float* outside [[buffer(5)]],
                  device const float* thermal [[buffer(6)]], device float* box [[buffer(7)]],
                  uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const uint plane = geo.box_x * geo.row;
    device float* field = box + x * geo.row + j;
    const int w = window_of(geo, x, j);
    if (packed_of[x * geo.box_y + j] < 0 || w < 0) {
        for (int c = 0; c < G; ++c) {
            field[c * plane] = 0.0f;
        }
        return;
    }
    const float t = node_weight[w];
    device const float* a0 = generator + (geo.velocity * geo.n_nodes + uint(node_index[w])) * GG;
    device const float* a1 = a0 + GG;
    device const float* s0 = outside + geo.velocity * GG;
    float d[G];
    for (int c = 0; c < G; ++c) {
        d[c] = 0.0f;
    }
    for (int h = 0; h < G; ++h) {
        for (int c = 0; c < G; ++c) {
            const int e = h * G + c;
            d[c] += ((1.0f - t) * a0[e] + t * a1[e] - s0[e]) * thermal[h];
        }
    }
    for (int c = 0; c < G; ++c) {
        field[c * plane] = d[c];
    }
}

// y = M^-1 delta (warm start): LU with partial pivoting of the interpolated M per window pixel (a
// singular M gives y = 0, as slab_pixel.h unprecondition), (1 - tau S0) delta off the window. Grid
// (By, Bx).
kernel void warm(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                 device const int* node_index [[buffer(2)]],
                 device const float* node_weight [[buffer(3)]],
                 device const float* inverse [[buffer(4)]],
                 device const float* outside [[buffer(5)]], constant float& tau [[buffer(6)]],
                 device const float* delta [[buffer(7)]], device float* y [[buffer(8)]],
                 uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const int p = packed_of[x * geo.box_y + j];
    if (p < 0) {
        return;
    }
    float b[G];
    for (int c = 0; c < G; ++c) {
        b[c] = delta[uint(p) + c * geo.pixels];
    }
    const int w = window_of(geo, x, j);
    if (w < 0) {
        float pumped[G];
        matvec(outside + geo.velocity * GG, b, pumped);
        for (int c = 0; c < G; ++c) {
            y[uint(p) + c * geo.pixels] = b[c] - tau * pumped[c];
        }
        return;
    }
    const float t = node_weight[w];
    device const float* a0 = inverse + (geo.velocity * geo.n_nodes + uint(node_index[w])) * GG;
    float a[GG];
    for (int e = 0; e < GG; ++e) {
        a[e] = (1.0f - t) * a0[e] + t * a0[GG + e];
    }
    bool singular = false;
    for (int k = 0; k < G; ++k) {
        int pivot = k;
        for (int i = k + 1; i < G; ++i) {
            pivot = fabs(a[k * G + i]) > fabs(a[k * G + pivot]) ? i : pivot;
        }
        for (int c = 0; c < G; ++c) {
            const float swap = a[c * G + k];
            a[c * G + k] = a[c * G + pivot];
            a[c * G + pivot] = swap;
        }
        const float sb = b[k];
        b[k] = b[pivot];
        b[pivot] = sb;
        singular = singular || a[k * G + k] == 0.0f;
        const float inv = 1.0f / a[k * G + k];
        for (int i = k + 1; i < G; ++i) {
            const float l = a[k * G + i] * inv;
            a[k * G + i] = l;
            for (int c = k + 1; c < G; ++c) {
                a[c * G + i] -= l * a[c * G + k];
            }
            b[i] -= l * b[k];
        }
    }
    for (int k = G - 1; k >= 0; --k) {
        float s = b[k];
        for (int c = k + 1; c < G; ++c) {
            s -= a[c * G + k] * b[c];
        }
        b[k] = s / a[k * G + k];
    }
    for (int c = 0; c < G; ++c) {
        y[uint(p) + c * geo.pixels] = singular ? 0.0f : b[c];
    }
}

// Field 0 = I on the window and the mask, 0 elsewhere and in the other fields (dwell time). Grid
// (By, Bx).
kernel void intensity_field(constant Geo& geo [[buffer(0)]],
                            device const int* packed_of [[buffer(1)]],
                            device const float* intensity [[buffer(2)]],
                            device float* box [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, x = gid.y;
    if (j >= geo.box_y || x >= geo.box_x) {
        return;
    }
    const uint plane = geo.box_x * geo.row;
    device float* field = box + x * geo.row + j;
    const int w = window_of(geo, x, j);
    field[0] = w >= 0 && packed_of[x * geo.box_y + j] >= 0 ? intensity[w] : 0.0f;
    for (int c = 1; c < G; ++c) {
        field[c * plane] = 0.0f;
    }
}

// Sums each of S values over the threadgroup into values[0] of lane i of SIMD group 0 (sum i):
// simd_sum, then the SIMD groups in order.
template <int S>
inline void group_sums(thread float (&values)[S], threadgroup float* scratch, uint lane,
                       uint simd) {
    for (int i = 0; i < S; ++i) {
        const float v = simd_sum(values[i]);
        if (lane == 0) {
            scratch[simd * S + i] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < uint(S)) {
        float s = 0.0f;
        for (uint k = 0; k < SWEEP_THREADS / SIMD; ++k) {
            s += scratch[k * S + lane];
        }
        values[0] = s;
    }
}

// Per window chunk of SWEEP_CHUNK pixels: partial[2 group] = sum I (G * I), partial[2 group + 1] =
// sum I^2 on the window and the mask; box field 0 holds G * I. One group per chunk.
kernel void dwell_sums(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                       device const float* intensity [[buffer(2)]],
                       device const float* box [[buffer(3)]], device float* partial [[buffer(4)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint local [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(SWEEP_THREADS / SIMD) * 2];
    float sums[2] = {0.0f, 0.0f};
    const uint count = geo.window_x * geo.window_y;
    const uint end = min(count, (group + 1) * SWEEP_CHUNK);
    for (uint w = group * SWEEP_CHUNK + local; w < end; w += SWEEP_THREADS) {
        const uint x = w / geo.window_y + geo.offset_x, j = w % geo.window_y + geo.offset_y;
        if (packed_of[x * geo.box_y + j] >= 0) {
            const float value = intensity[w];
            sums[0] = fma(value, box[x * geo.row + j], sums[0]);
            sums[1] = fma(value, value, sums[1]);
        }
    }
    group_sums<2>(sums, scratch, lane, simd);
    if (simd == 0 && lane < 2) {
        partial[group * 2 + lane] = sums[0];
    }
}

// Dots of the B vectors U_(first + i) (i < B) with w, plus w . w if `norm`, per chunk of
// SWEEP_CHUNK entries: partial[group stride + first + i], and partial[group stride + norm_at].
template <int B>
kernel void
dots(device const float* vectors [[buffer(0)]], constant uint& n [[buffer(1)]],
     device const float* w [[buffer(2)]], device float* partial [[buffer(3)]],
     constant uint4& layout [[buffer(4)]], // first, stride, norm (0 or 1), norm_at
     uint group [[threadgroup_position_in_grid]], uint local [[thread_position_in_threadgroup]],
     uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(SWEEP_THREADS / SIMD) * (B + 1)];
    float sums[B + 1];
    for (int i = 0; i <= B; ++i) {
        sums[i] = 0.0f;
    }
    const uint first = layout.x, stride = layout.y;
    const uint end = min(n, (group + 1) * SWEEP_CHUNK);
    for (uint e = group * SWEEP_CHUNK + local; e < end; e += SWEEP_THREADS) {
        const float we = w[e];
        for (int i = 0; i < B; ++i) {
            sums[i] = fma(vectors[(first + uint(i)) * n + e], we, sums[i]);
        }
        sums[B] = fma(we, we, sums[B]);
    }
    group_sums<B + 1>(sums, scratch, lane, simd);
    if (simd == 0 && lane < uint(B)) {
        partial[group * stride + first + lane] = sums[0];
    } else if (simd == 0 && lane == uint(B) && layout.z != 0) {
        partial[group * stride + layout.w] = sums[0];
    }
}

#define DOTS_INSTANCE(B)                                                                           \
    template [[host_name("dots_" #B)]] kernel void dots<B>(                                        \
        device const float*, constant uint&, device const float*, device float*, constant uint4&,  \
        uint, uint, uint, uint);
DOTS_INSTANCE(1)
DOTS_INSTANCE(2)
DOTS_INSTANCE(3)
DOTS_INSTANCE(4)
DOTS_INSTANCE(5)
DOTS_INSTANCE(6)
DOTS_INSTANCE(7)
DOTS_INSTANCE(8)

// c_i = scale_i^2 sum_groups partial[group stride + i] for i < count: the Gram-Schmidt coefficients
// of an unnormalised basis (V_i = scale_i U_i, h_i = V_i . w, w -= h_i V_i), each sum compensated
// (Neumaier) so that it is the float64 sum to float32 rounding. One thread per coefficient.
kernel void coefficients(device const float* partial [[buffer(0)]],
                         constant uint3& layout [[buffer(1)]], // groups, stride, count
                         device const float* scale [[buffer(2)]], device float* c [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= layout.z) {
        return;
    }
    float sum = 0.0f, compensation = 0.0f;
    for (uint g = 0; g < layout.x; ++g) {
        const float term = partial[g * layout.y + i];
        const float t = sum + term;
        compensation += fabs(sum) >= fabs(term) ? (sum - t) + term : (term - t) + sum;
        sum = t;
    }
    c[i] = ((sum + compensation) * scale[i]) * scale[i];
}

// w -= sum_i c_i U_i (i < count), or w = -sum_i c_i U_i if `assign`; partial[group] = the chunk's
// w . w. One group per chunk of SWEEP_CHUNK entries.
kernel void
update(device const float* vectors [[buffer(0)]], constant uint& n [[buffer(1)]],
       device const float* c [[buffer(2)]], device float* w [[buffer(3)]],
       device float* partial [[buffer(4)]], constant uint2& mode [[buffer(5)]], // count, assign
       uint group [[threadgroup_position_in_grid]], uint local [[thread_position_in_threadgroup]],
       uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[SWEEP_THREADS / SIMD];
    float sums[1] = {0.0f};
    const uint end = min(n, (group + 1) * SWEEP_CHUNK);
    for (uint e = group * SWEEP_CHUNK + local; e < end; e += SWEEP_THREADS) {
        float we = mode.y != 0 ? 0.0f : w[e];
        for (uint i = 0; i < mode.x; ++i) {
            we = fma(-c[i], vectors[i * n + e], we);
        }
        w[e] = we;
        sums[0] = fma(we, we, sums[0]);
    }
    group_sums<1>(sums, scratch, lane, simd);
    if (simd == 0 && lane == 0) {
        partial[group] = sums[0];
    }
}

kernel void fill(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]],
                 constant float& value [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = value;
    }
}

kernel void copy(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                 constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = in[i];
    }
}
