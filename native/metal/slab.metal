// float32 Metal kernels of the tier-2 plane slab (native/metal/slab.cpp, solve.cpp): ports of
// native/cuda/pixels.cu and sweeps.cu with the arithmetic of native/cpu/slab_pixel.h, one velocity
// class per dispatch. A slab of two intensity axes (n_defect > 1) interpolates its tables
// bilinearly on node index i n_defect + k, one of AK_DEFECT_LISTED takes its pixels' own four nodes
// and weights (slab_pixel.h Corners); one of AK_DEFECT_WEIGHTS (n_base > 0) sums its n_defect terms
// at the caller's weights on node index i n_defect (slab_pixel.h Weighted). The host prepends the
// defines G (ground states), SWEEP_THREADS (threads of a sweep group), SIMD (lanes of a SIMD group)
// and SWEEP_CHUNK (entries of one float32 partial sum), from slab.h, START_SUMS from
// native/cpu/class_starts.h, and FINE_TAPS and FINE_FIRST from native/cpu/slab_fine.h (slab.cpp
// kernel_prelude), and compiles this source at run time with fast math off. Tables are column-major
// g x g blocks, class-major [V][n_nodes][n_defect][g][g]. Packed vectors are [g][P]; the box is
// [FIELDS][Bx][By] complex numbers, component c the real (c even) or imaginary part of field c / 2:
// the multiplier is real and even, so one complex transform convolves two real fields.
#include <metal_stdlib>
using namespace metal;

#define GG (G * G)
#define FIELDS ((G + 1) / 2)

struct Geo {
    uint box_x, box_y;
    uint window_x, window_y, offset_x, offset_y;
    uint pixels, n_nodes, velocity; // velocity: the class of the dispatch
    float rate;                     // gamma_c, s^-1
    uint n_defect;                  // I_d nodes or terms K; 1: one intensity axis
    uint n_base;                    // AK_DEFECT_WEIGHTS: the base terms M reads; 0: no term weights
    uint listed;                    // 1: AK_DEFECT_LISTED
    uint exact;                     // 1: `slot` gives some window pixels their own M; 0: unread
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

// The four table nodes of a window pixel and their weights (slab_pixel.h Corners): `at` their float
// offsets on a class's table.
struct Corners {
    uint4 at;
    float4 weight;
};

// The Corners of window pixel w on a class table of `size` floats per node: those of its bilinear
// cell of low node node_index[w] ((i + 1, k) n_defect nodes on, (i, k + 1) one node on), t =
// node_weight[w] and u = defect_weight[w]; `listed`: node_index and defect_weight hold [w][4] its
// nodes and weights.
inline Corners corners_of(uint listed, uint n_defect, device const int* node_index,
                          device const float* node_weight, device const float* defect_weight, int w,
                          uint size) {
    if (listed != 0) {
        return {uint4(((device const int4*)node_index)[w]) * size,
                ((device const float4*)defect_weight)[w]};
    } else {
        const float t = node_weight[w], u = defect_weight[w];
        return {(uint(node_index[w]) + uint4(0, n_defect, 1, n_defect + 1)) * size,
                float4((1.0f - u) * (1.0f - t), (1.0f - u) * t, u * (1.0f - t), u * t)};
    }
}

// Entry e of the pixel's interpolated table, `table` its class's (slab_pixel.h interpolate).
inline float interpolate(device const float* table, Corners c, uint e) {
    return c.weight[0] * table[c.at[0] + e] + c.weight[1] * table[c.at[1] + e] +
           c.weight[2] * table[c.at[2] + e] + c.weight[3] * table[c.at[3] + e];
}

// out = A y, A the pixel's interpolated g x g block of the class table `table` (slab_pixel.h
// matvec_corners).
inline void matvec_corners(device const float* table, Corners c, thread const float* y,
                           thread float* out) {
    device const float* a0 = table + c.at[0];
    device const float* a1 = table + c.at[1];
    device const float* a2 = table + c.at[2];
    device const float* a3 = table + c.at[3];
    for (int i = 0; i < G; ++i) {
        out[i] = 0.0f;
    }
    for (int j = 0; j < G; ++j) {
        const float4 yj = c.weight * y[j];
        for (int i = 0; i < G; ++i) {
            const int e = j * G + i;
            out[i] += a0[e] * yj[0] + a1[e] * yj[1] + a2[e] * yj[2] + a3[e] * yj[3];
        }
    }
}

// Entry e of the pixel's weighted table: sum_(k < n) a_k X[i][k] + b_k X[i+1][k], term k of node i
// at low[k across], of node i + 1 `along` floats on, a_k at weight[2 k stride] and b_k at
// weight[(2 k + 1) stride] (slab_pixel.h interpolate of Weighted).
inline float interpolate_terms(device const float* low, uint along, uint across,
                               device const float* weight, uint stride, uint n, uint e) {
    float sum = 0.0f;
    for (uint k = 0; k < n; ++k) {
        device const float* x = low + k * across + e;
        sum += weight[2 * k * stride] * x[0] + weight[(2 * k + 1) * stride] * x[along];
    }
    return sum;
}

// out = A y, A the pixel's first n weighted g x g terms (laid out as interpolate_terms's, across
// GG): per term, matvec_between's products at (a_k, b_k) (slab_pixel.h matvec_terms).
inline void matvec_terms(device const float* low, uint along, device const float* weight,
                         uint stride, uint n, thread const float* y, thread float* out) {
    for (int i = 0; i < G; ++i) {
        out[i] = 0.0f;
    }
    for (uint k = 0; k < n; ++k) {
        device const float* a0 = low + k * GG;
        device const float* a1 = a0 + along;
        const float w0 = weight[2 * k * stride], w1 = weight[(2 * k + 1) * stride];
        for (int j = 0; j < G; ++j) {
            const float y0 = w0 * y[j], y1 = w1 * y[j];
            for (int i = 0; i < G; ++i) {
                out[i] += a0[j * G + i] * y0 + a1[j * G + i] * y1;
            }
        }
    }
}

// Float offset of class `velocity` in a table of `size` floats per node.
inline uint class_at(constant Geo& geo, uint size) {
    return geo.velocity * geo.n_nodes * geo.n_defect * size;
}

// out = S y (or M y) at window pixel w of the table from `table`: between two nodes, on its four
// nodes, or its first `terms` weighted terms (AK_DEFECT_WEIGHTS: K for S, n_base for M).
inline void matvec_pixel(constant Geo& geo, device const int* node_index,
                         device const float* node_weight, device const float* defect_weight,
                         device const float* table, uint terms, int w, thread const float* y,
                         thread float* out) {
    device const float* first = table + class_at(geo, GG);
    if (geo.n_base > 0) {
        matvec_terms(first + uint(node_index[w]) * GG, geo.n_defect * GG, defect_weight + w,
                     geo.window_x * geo.window_y, terms, y, out);
    } else if (geo.listed != 0 || geo.n_defect > 1) {
        const Corners c =
            corners_of(geo.listed, geo.n_defect, node_index, node_weight, defect_weight, w, GG);
        matvec_corners(first, c, y, out);
    } else {
        matvec_between(first + uint(node_index[w]) * GG, node_weight[w], y, out);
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

// The block of window pixel w's own M (slab.h DeviceInverses), -1 where M interpolates the node
// inverses.
inline int exact_block(constant Geo& geo, device const int* slot, int w) {
    return geo.exact != 0 && w >= 0 ? slot[w] : -1;
}

// x = M y at window pixel w (its own inverse in `exact` or the interpolated node inverses) or off
// the window (w < 0, M0).
inline void precondition_pixel(constant Geo& geo, device const int* node_index,
                               device const float* node_weight, device const float* defect_weight,
                               device const float* inverse, device const float* inverse_outside,
                               device const int* slot, device const float* exact, int w,
                               thread const float* y, thread float* x) {
    const int own = exact_block(geo, slot, w);
    if (own >= 0) {
        matvec(exact + own * GG, y, x);
    } else if (w >= 0) {
        matvec_pixel(geo, node_index, node_weight, defect_weight, inverse, geo.n_base, w, y, x);
    } else {
        matvec(inverse_outside + geo.velocity * GG, y, x);
    }
}

// The mask pixel a pixel-kernel thread takes: its box index x By + j, its packed index and its
// window index (-1 off the window).
struct Pixel {
    uint box, packed;
    int window;
};

// The pixel of thread i: pixel_order[i] (slab.cpp order_group).
inline Pixel ordered_pixel(constant Geo& geo, device const int* order, device const int* packed_of,
                           uint i) {
    const uint k = uint(order[i]);
    return {k, uint(packed_of[k]), window_of(geo, k / geo.box_y, k % geo.box_y)};
}

// Component c of box pixel k, in floats from the box's start.
inline uint box_at(constant Geo& geo, uint k, uint c) {
    return 2 * (c / 2 * geo.box_x * geo.box_y + k) + c % 2;
}

// The G components of box pixel k; for odd G the last imaginary part is 0.
inline void put_box(constant Geo& geo, device float* box, uint k, thread const float* value) {
    for (uint c = 0; c < 2 * FIELDS; ++c) {
        box[box_at(geo, k, c)] = c < G ? value[c] : 0.0f;
    }
}

// Pass 1 of A M (scale y): stored = x = M (scale y), box = (gamma_c + S) x on the mask. Grid (P),
// the pixels in pixel_order, as every pixel kernel.
kernel void pump(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                 device const int* node_index [[buffer(2)]],
                 device const float* node_weight [[buffer(3)]],
                 device const float* inverse [[buffer(4)]],
                 device const float* generator [[buffer(5)]],
                 device const float* inverse_outside [[buffer(6)]],
                 device const float* outside [[buffer(7)]], device const float* y [[buffer(8)]],
                 constant float& scale [[buffer(9)]], device float* stored [[buffer(10)]],
                 device float* box [[buffer(11)]], device const float* defect_weight [[buffer(12)]],
                 device const int* order [[buffer(13)]], device const int* slot [[buffer(14)]],
                 device const float* exact [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    const int w = at.window;
    float yv[G], xv[G], pv[G];
    for (int c = 0; c < G; ++c) {
        yv[c] = scale * y[at.packed + c * geo.pixels];
    }
    precondition_pixel(geo, node_index, node_weight, defect_weight, inverse, inverse_outside, slot,
                       exact, w, yv, xv);
    if (w >= 0) {
        matvec_pixel(geo, node_index, node_weight, defect_weight, generator, geo.n_defect, w, xv,
                     pv);
    } else {
        matvec(outside + geo.velocity * GG, xv, pv);
    }
    for (int c = 0; c < G; ++c) {
        stored[at.packed + c * geo.pixels] = xv[c];
        pv[c] += geo.rate * xv[c];
    }
    put_box(geo, box, at.box, pv);
}

// delta = M y on the mask (apply_preconditioner).
kernel void
precondition(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
             device const int* node_index [[buffer(2)]],
             device const float* node_weight [[buffer(3)]],
             device const float* inverse [[buffer(4)]],
             device const float* inverse_outside [[buffer(5)]], device const float* y [[buffer(6)]],
             device float* delta [[buffer(7)]], device const float* defect_weight [[buffer(8)]],
             device const int* order [[buffer(9)]], device const int* slot [[buffer(10)]],
             device const float* exact [[buffer(11)]], uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    float yv[G], xv[G];
    for (int c = 0; c < G; ++c) {
        yv[c] = y[at.packed + c * geo.pixels];
    }
    precondition_pixel(geo, node_index, node_weight, defect_weight, inverse, inverse_outside, slot,
                       exact, at.window, yv, xv);
    for (int c = 0; c < G; ++c) {
        delta[at.packed + c * geo.pixels] = xv[c];
    }
}

// Pass 3: out = stored - box on the mask (subtract != 0, the operator), or out = box (the
// right-hand side).
kernel void drain(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                  device const float* stored [[buffer(2)]], device const float* box [[buffer(3)]],
                  device float* out [[buffer(4)]], constant uint& subtract [[buffer(5)]],
                  device const int* order [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    for (int c = 0; c < G; ++c) {
        const uint e = at.packed + c * geo.pixels;
        const float conv = box[box_at(geo, at.box, c)];
        out[e] = subtract != 0 ? stored[e] - conv : conv;
    }
}

// The box off the mask = 0, before VkFFT, which reads all of it. Grid (Bx By).
kernel void clear_outside(constant Geo& geo [[buffer(0)]],
                          device const int* packed_of [[buffer(1)]],
                          device float2* box [[buffer(2)]], uint k [[thread_position_in_grid]]) {
    if (packed_of[k] >= 0) {
        return;
    }
    for (uint f = 0; f < FIELDS; ++f) {
        box[f * geo.box_x * geo.box_y + k] = float2(0.0f);
    }
}

// spectrum *= the real multiplier [Bx][By] (times 1 / (Bx By)), between VkFFT's transforms. Grid
// (Bx By).
kernel void multiply(constant Geo& geo [[buffer(0)]], device const float* multiplier [[buffer(1)]],
                     device float2* spectrum [[buffer(2)]], uint k [[thread_position_in_grid]]) {
    for (uint f = 0; f < FIELDS; ++f) {
        spectrum[f * geo.box_x * geo.box_y + k] *= multiplier[k];
    }
}

// The drive (1 - t) D_i + t D_(i+1) on the window, zero on the mask off it: D_k = (S_k - S0)
// p_th formed in float64 on the host (native/cpu/slab_tables.h drive_table), so that S ~ S0 does
// not cancel in float32; equal to slab_pixel.h drive in exact arithmetic. Two axes or listed nodes:
// the four nodes' D weighted; AK_DEFECT_WEIGHTS its K terms' D weighted.
kernel void drive(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
                  device const int* node_index [[buffer(2)]],
                  device const float* node_weight [[buffer(3)]],
                  device const float* table [[buffer(4)]], device float* box [[buffer(5)]],
                  device const float* defect_weight [[buffer(6)]],
                  device const int* order [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    const int w = at.window;
    float d[G] = {0.0f};
    if (w >= 0) {
        device const float* first = table + class_at(geo, G);
        device const float* d0 = first + uint(node_index[w]) * G; // not of listed nodes
        if (geo.n_base > 0) {
            for (int c = 0; c < G; ++c) {
                d[c] = interpolate_terms(d0, geo.n_defect * G, G, defect_weight + w,
                                         geo.window_x * geo.window_y, geo.n_defect, c);
            }
        } else if (geo.listed != 0 || geo.n_defect > 1) {
            const Corners nodes =
                corners_of(geo.listed, geo.n_defect, node_index, node_weight, defect_weight, w, G);
            for (int c = 0; c < G; ++c) {
                d[c] = interpolate(first, nodes, c);
            }
        } else {
            const float t = node_weight[w];
            for (int c = 0; c < G; ++c) {
                d[c] = (1.0f - t) * d0[c] + t * d0[G + c];
            }
        }
    }
    put_box(geo, box, at.box, d);
}

// y = M^-1 delta (warm start: delta the class's initial plus the first start_order differences,
// native/cpu/class_starts.h start_entry) up to the interpolation, without a per-pixel solve: where
// M and S are the interpolations of the node inverses (1 - tau S_k)^-1 and generators S_k,
// y0 = (1 - tau S) delta is exact at the nodes and M y0 = (1 + E) delta between them; the
// correction y = y0 + (1 - tau S)(delta - M y0) leaves M y = (1 - E^2) delta. Off the window y = (1
// - tau S0) delta and at a pixel with its own M (slot) y = y0, both exact. AK_DEFECT_WEIGHTS: S of
// the base terms, as M's.
kernel void
warm(constant Geo& geo [[buffer(0)]], device const int* packed_of [[buffer(1)]],
     device const int* node_index [[buffer(2)]], device const float* node_weight [[buffer(3)]],
     device const float* inverse [[buffer(4)]], device const float* outside [[buffer(5)]],
     constant float& tau [[buffer(6)]], device const float* delta [[buffer(7)]],
     device float* y [[buffer(8)]], device const float* defect_weight [[buffer(9)]],
     device const int* order [[buffer(10)]], device const float* generator [[buffer(11)]],
     device const float* differences [[buffer(12)]], device const uint& start_order [[buffer(13)]],
     device const int* slot [[buffer(14)]], uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    const int w = at.window;
    float b[G], pumped[G];
    for (uint c = 0; c < G; ++c) {
        const uint e = at.packed + c * geo.pixels;
        b[c] = delta[e];
        for (uint j = 0; j < start_order; ++j) {
            b[c] += differences[j * G * geo.pixels + e];
        }
    }
    if (w < 0) {
        matvec(outside + geo.velocity * GG, b, pumped);
        for (int c = 0; c < G; ++c) {
            y[at.packed + c * geo.pixels] = b[c] - tau * pumped[c];
        }
        return;
    }
    float y0[G], r[G];
    const uint bases = geo.n_base; // AK_DEFECT_WEIGHTS: S of the bases, the S of M
    matvec_pixel(geo, node_index, node_weight, defect_weight, generator, bases, w, b, pumped);
    for (int c = 0; c < G; ++c) {
        y0[c] = b[c] - tau * pumped[c];
    }
    if (exact_block(geo, slot, w) >= 0) {
        for (int c = 0; c < G; ++c) {
            y[at.packed + c * geo.pixels] = y0[c];
        }
        return;
    }
    matvec_pixel(geo, node_index, node_weight, defect_weight, inverse, bases, w, y0, r);
    for (int c = 0; c < G; ++c) {
        r[c] = b[c] - r[c];
    }
    matvec_pixel(geo, node_index, node_weight, defect_weight, generator, bases, w, r, pumped);
    for (int c = 0; c < G; ++c) {
        y[at.packed + c * geo.pixels] = y0[c] + (r[c] - tau * pumped[c]);
    }
}

// Component 0 = I on the window, 0 on the mask off it and in the other components (dwell time).
kernel void intensity_field(constant Geo& geo [[buffer(0)]],
                            device const int* packed_of [[buffer(1)]],
                            device const float* intensity [[buffer(2)]],
                            device float* box [[buffer(3)]], device const int* order [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    const Pixel at = ordered_pixel(geo, order, packed_of, i);
    float value[G] = {0.0f};
    value[0] = at.window >= 0 ? intensity[at.window] : 0.0f;
    put_box(geo, box, at.box, value);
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
// sum I^2 on the window and the mask; box component 0 holds G * I. One group per chunk.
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
        const uint k = x * geo.box_y + j;
        if (packed_of[k] >= 0) {
            const float value = intensity[w];
            sums[0] = fma(value, box[box_at(geo, k, 0)], sums[0]);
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

// dots_1 .. dots_DOT_BLOCK (slab.h): slab.cpp compile looks each up (AK_E_PLAN if one is missing).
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

// Adds `term` to sum + compensation (Neumaier).
inline void add_compensated(thread float& sum, thread float& compensation, float term) {
    const float t = sum + term;
    compensation += fabs(sum) >= fabs(term) ? (sum - t) + term : (term - t) + sum;
    sum = t;
}

// sum_(g < count) values[g stride] on every lane of a full SIMD group, compensated so that it is
// the float64 sum to float32 rounding. Each lane reads every SIMD-th value: one thread alone waits
// for one cache line after another. Partner lanes then add their sums, the same bits on both.
inline float compensated_sum(device const float* values, uint count, uint stride, uint lane) {
    float sum = 0.0f, compensation = 0.0f;
    for (uint g = lane; g < count; g += SIMD) {
        add_compensated(sum, compensation, values[g * stride]);
    }
    for (uint bit = SIMD / 2; bit > 0; bit /= 2) {
        const ushort partner = ushort(lane ^ bit);
        const float other = simd_shuffle(sum, partner);
        compensation += simd_shuffle(compensation, partner);
        add_compensated(sum, compensation, other);
    }
    return sum + compensation;
}

// c_i = scale_i^2 sum_groups partial[group stride + i] for i < count: the Gram-Schmidt coefficients
// of an unnormalised basis (V_i = scale_i U_i, h_i = V_i . w, w -= h_i V_i), each sum compensated.
// One SIMD group per coefficient i.
kernel void coefficients(device const float* partial [[buffer(0)]],
                         constant uint2& layout [[buffer(1)]], // groups, stride
                         device const float* scale [[buffer(2)]], device float* c [[buffer(3)]],
                         uint i [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const float sum = compensated_sum(partial + i, layout.x, layout.y, lane);
    if (lane == 0) {
        c[i] = (sum * scale[i]) * scale[i];
    }
}

// scale[0] = sign / sqrt(sum_groups partial[group]), the sum compensated: the first Arnoldi step's
// scale_0 = sign / |U_0| (native/cpu/gmres_control.h) from the start's |U_0|^2 per chunk. One SIMD
// group.
kernel void start_scale(device const float* partial [[buffer(0)]],
                        constant uint& groups [[buffer(1)]], constant float& sign [[buffer(2)]],
                        device float* scale [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const float sum = compensated_sum(partial, groups, 1, lane);
    if (lane == 0) {
        scale[0] = sign / sqrt(sum);
    }
}

// native/cpu/class_starts.h advance_entry per chunk of SWEEP_CHUNK entries, `initial` without its
// extrapolation: the `top` differences advanced by the last solved class, partial[group stride + j]
// = |nabla^j E|^2 for j <= top. The class and the differences are in units of its device_scale,
// the result in the next class's: ratio = the former over the latter, a power of two.
kernel void
advance_start(device const float* solution [[buffer(0)]], device const float* initial [[buffer(1)]],
              device float* differences [[buffer(2)]], device float* partial [[buffer(3)]],
              constant packed_uint3& layout [[buffer(4)]], // n, stride, top
              constant float& ratio [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
              uint local [[thread_position_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]],
              uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(SWEEP_THREADS / SIMD) * START_SUMS];
    float sums[START_SUMS] = {0.0f};
    const uint n = layout.x, top = layout.z;
    const uint end = min(n, (group + 1) * SWEEP_CHUNK);
    for (uint e = group * SWEEP_CHUNK + local; e < end; e += SWEEP_THREADS) {
        float next = ratio * (solution[e] - initial[e]);
        for (uint j = 0; j < top; ++j) {
            const float before = ratio * differences[j * n + e];
            differences[j * n + e] = next;
            sums[j] = fma(next, next, sums[j]);
            next -= before;
        }
        sums[top] = fma(next, next, sums[top]);
    }
    group_sums<START_SUMS>(sums, scratch, lane, simd);
    if (simd == 0 && lane < START_SUMS) {
        partial[group * layout.y + lane] = sums[0];
    }
}

// native/cpu/class_starts.h next_order from advance_start's partial sums. One SIMD group.
kernel void next_order(device const float* partial [[buffer(0)]],
                       constant uint4& layout [[buffer(1)]], // groups, stride, solved, top
                       constant uint& cold [[buffer(2)]], constant float& gain [[buffer(3)]],
                       device uint& order [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
    const uint solved = layout.z;
    float least = compensated_sum(partial, layout.x, layout.y, lane);
    uint best = solved == 1 && cold != 0 && least > 0.0f ? 1 : 0;
    for (uint k = 1; k <= min(solved - 1, layout.w); ++k) {
        const float sum = compensated_sum(partial + k, layout.x, layout.y, lane);
        if (sum < gain * least) {
            best = k;
            least = sum;
        }
    }
    if (lane == 0) {
        order = best;
    }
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

// One pipelined Arnoldi step (solve.cpp PipelinedClass::step), C = k + 1 basis vectors, with W =
// A M U_k in `ahead` and Z = A M W in U_(k+1): U_(k+1) = s W - sum_j cu_j U_j and, by linearity,
// ahead = A M U_(k+1) = s Z - sa W - sum_j ca_j U_j (cu_j = c[j], ca_j = c[stride + j], j < C). The
// count is the instance's C: the basis vectors held in registers and the sums are sized to it. Per
// chunk of SWEEP_CHUNK entries: partial[group stride + j] = U_j . ahead for j < C,
// partial[group stride + C] = U_(k+1) . ahead, partial[group stride + stride - 1] = ahead . ahead,
// norms[group] = U_(k+1) . U_(k+1). With `last` (no step follows) only norms: nothing written, Z
// not read.
template <int C>
kernel void
arnoldi(device float* basis [[buffer(0)]], constant uint& n [[buffer(1)]],
        device const float* c [[buffer(2)]], device float* ahead [[buffer(3)]],
        device float* partial [[buffer(4)]], device float* norms [[buffer(5)]],
        constant uint2& layout [[buffer(6)]], // stride, last
        constant float2& scale [[buffer(7)]], // s, sa
        uint group [[threadgroup_position_in_grid]], uint local [[thread_position_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr int UW = C, WW = C + 1, UU = C + 2;
    threadgroup float scratch[(SWEEP_THREADS / SIMD) * (C + 3)];
    float sums[C + 3];
    for (int i = 0; i < C + 3; ++i) {
        sums[i] = 0.0f;
    }
    const uint count = uint(C), stride = layout.x;
    const bool last = layout.y != 0;
    device const float* ca = c + stride;
    device float* next = basis + count * n;
    const uint end = min(n, (group + 1) * SWEEP_CHUNK);
    for (uint e = group * SWEEP_CHUNK + local; e < end; e += SWEEP_THREADS) {
        const float we = ahead[e];
        float u = scale.x * we, w = last ? 0.0f : fma(-scale.y, we, scale.x * next[e]);
        float held_u[C];
        for (int j = 0; j < C; ++j) { // unrolled: held_u stays in registers
            held_u[j] = basis[uint(j) * n + e];
            u = fma(-c[j], held_u[j], u);
            w = fma(-ca[j], held_u[j], w);
        }
        sums[UU] = fma(u, u, sums[UU]);
        if (!last) {
            next[e] = u;
            ahead[e] = w;
            for (int j = 0; j < C; ++j) {
                sums[j] = fma(held_u[j], w, sums[j]);
            }
            sums[UW] = fma(u, w, sums[UW]);
            sums[WW] = fma(w, w, sums[WW]);
        }
    }
    group_sums<C + 3>(sums, scratch, lane, simd);
    if (simd != 0) {
        return;
    } else if (lane == uint(UU)) {
        norms[group] = sums[0];
    } else if (last) {
        return;
    } else if (lane < count) {
        partial[group * stride + lane] = sums[0];
    } else if (lane == uint(UW)) {
        partial[group * stride + count] = sums[0];
    } else if (lane == uint(WW)) {
        partial[group * stride + stride - 1] = sums[0];
    }
}

// arnoldi_1 .. arnoldi_ARNOLDI_DOTS (slab.h): slab.cpp compile looks each up.
#define ARNOLDI_INSTANCE(C)                                                                        \
    template [[host_name("arnoldi_" #C)]] kernel void arnoldi<C>(                                  \
        device float*, constant uint&, device const float*, device float*, device float*,          \
        device float*, constant uint2&, constant float2&, uint, uint, uint, uint);
ARNOLDI_INSTANCE(1)
ARNOLDI_INSTANCE(2)
ARNOLDI_INSTANCE(3)
ARNOLDI_INSTANCE(4)
ARNOLDI_INSTANCE(5)
ARNOLDI_INSTANCE(6)
ARNOLDI_INSTANCE(7)
ARNOLDI_INSTANCE(8)
ARNOLDI_INSTANCE(9)
ARNOLDI_INSTANCE(10)
ARNOLDI_INSTANCE(11)
ARNOLDI_INSTANCE(12)
ARNOLDI_INSTANCE(13)
ARNOLDI_INSTANCE(14)
ARNOLDI_INSTANCE(15)
ARNOLDI_INSTANCE(16)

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

// ---- Fine readout (native/metal/fine.cpp, ak_slab_fine_chi): ports of native/cpu/slab_fine.h and
// slab_pixel.h's node_lookup. FINE_TAPS and FINE_FIRST come from the host (slab_fine.h). The
// deviation is a dense patch [V g][Wx + FINE_TAPS - 1][Wy + FINE_TAPS - 1] of the window's box
// rows and columns from FINE_FIRST on (wrapped), 0 off the mask, with on_mask [rows][columns].
// The readout is the change of chi from the thermal populations at node i (fine.cpp
// fill_tables), so that float32 rounds the contrast, not chi itself.

struct FineGeo {
    uint factor_x, factor_y;
    uint patch_x, patch_y; // patch rows and columns: Wx + FINE_TAPS - 1, Wy + FINE_TAPS - 1
    uint fine_y;           // fy Wy
    uint first_row;        // fine row of the band's first tile row
    uint band_rows;        // fine rows of the band
    uint n_velocity, n_nodes;
    uint n_defect;    // I_d nodes; 1: one intensity axis (fine_chi), else fine_chi_grid
    uint n_readouts;  // readout tables of a fine_chi_grid dispatch, <= FINE_READOUTS
    uint fine_pixels; // fx Wx fy Wy: the stride of the intensity axes and of the chi planes
};

// slab_fine.h lagrange_weights in float32.
inline void lagrange_weights(float t, uint valid, thread float* weight) {
    for (int k = 0; k < FINE_TAPS; ++k) {
        float w = 0.0f;
        if ((valid >> k & 1u) != 0u) {
            w = 1.0f;
            for (int r = 0; r < FINE_TAPS; ++r) {
                if (r != k && (valid >> r & 1u) != 0u) {
                    w *= (t - float(r + FINE_FIRST)) / float(k - r);
                }
            }
        }
        weight[k] = w;
    }
}

// slab_pixel.h node_lookup in float32; inverse_step[i] = 1 / log(I_(i+1) / I_i) (float64 on the
// host).
inline uint node_lookup(device const float* nodes, uint n_nodes, device const float* inverse_step,
                        float intensity, thread float& weight) {
    const float positive = intensity < 0.0f ? 0.0f : intensity;
    const float c = positive > nodes[n_nodes - 1] ? nodes[n_nodes - 1] : positive;
    uint low = 1, high = n_nodes - 1;
    while (low < high) {
        const uint middle = (low + high) / 2;
        if (c < nodes[middle]) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    const uint i = low - 1;
    weight = i == 0 ? c / nodes[1] : log(c / nodes[i]) * inverse_step[i];
    return i;
}

// The x pass of one band: tile[row][e][b] = sum_k w_k patch[e][u / fx + k][b], the Lagrange
// weights at (u % fx) / fx of the stencil rows on the mask in patch column b (slab_fine.cpp
// fill_tile); valid[row][b] = 1 if any is. Grid (patch_y, band_rows).
kernel void fine_rows(constant FineGeo& fg [[buffer(0)]], device const float* patch [[buffer(1)]],
                      device const uchar* on_mask [[buffer(2)]], device float* tile [[buffer(3)]],
                      device uchar* valid [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.x, row = gid.y;
    if (b >= fg.patch_y || row >= fg.band_rows) {
        return;
    }
    const uint u = fg.first_row + row, coarse = u / fg.factor_x;
    uint bits = 0u;
    for (int k = 0; k < FINE_TAPS; ++k) {
        bits |= on_mask[(coarse + k) * fg.patch_y + b] != 0 ? 1u << k : 0u;
    }
    float w[FINE_TAPS];
    lagrange_weights(float(u % fg.factor_x) / float(fg.factor_x), bits, w);
    const uint n_e = fg.n_velocity * G, plane = fg.patch_x * fg.patch_y;
    device const float* source = patch + coarse * fg.patch_y + b;
    device float* out = tile + row * n_e * fg.patch_y + b;
    for (uint e = 0; e < n_e; ++e) {
        float sum = 0.0f;
        for (int k = 0; k < FINE_TAPS; ++k) {
            sum += w[k] != 0.0f ? w[k] * source[e * plane + k * fg.patch_y] : 0.0f;
        }
        out[e * fg.patch_y] = sum;
    }
    valid[row * fg.patch_y + b] = bits != 0u ? 1 : 0;
}

// chi - chi_ref(0) of each fine pixel of the band (slab_fine.cpp fine_chunk, slab_pixel.h
// chi_pixel): the node lookup, the y pass from the tile (on the fine mask; delta = 0 off it), and
// per class v with N0 = r_i . p_th, D0 = tr_i . p_th (node i) and the changes
// dN = t (N0(i+1) - N0) + r(t) . delta, dD = t (D0(i+1) - D0) + tr(t) . delta:
// (N0 + dN) / (D0 + dD) - N0 / D0 = (dN D0 - N0 dD) / (D0 (D0 + dD)); plus chi_ref(i) - chi_ref(0).
// entry [n_nodes][V g] (re r, im r, tr, 0); klass [n_nodes][V] (re N0, im N0, D0, 0) and
// [n_nodes][V] (re dN0, im dN0, dD0, 0) after it; offset [n_nodes]. Grid (fine_y, band_rows).
kernel void
fine_chi(constant FineGeo& fg [[buffer(0)]], device const float* intensity [[buffer(1)]],
         device const int* runs [[buffer(2)]], device const float* tile [[buffer(3)]],
         device const uchar* valid [[buffer(4)]], device const float* nodes [[buffer(5)]],
         device const float* inverse_step [[buffer(6)]], device const float4* entry [[buffer(7)]],
         device const float4* klass [[buffer(8)]], device const float2* offset [[buffer(9)]],
         device float2* chi [[buffer(10)]], uint2 gid [[thread_position_in_grid]]) {
    const uint w = gid.x, row = gid.y;
    if (w >= fg.fine_y || row >= fg.band_rows) {
        return;
    }
    const uint u = fg.first_row + row, pixel = u * fg.fine_y + w;
    float t = 0.0f;
    const uint i = node_lookup(nodes, fg.n_nodes, inverse_step, intensity[pixel], t);
    const bool on = int(w) >= runs[2 * u] && int(w) < runs[2 * u + 1];
    const uint column = w / fg.factor_y;
    float wy[FINE_TAPS];
    uint bits = 0u;
    for (int k = 0; k < FINE_TAPS; ++k) {
        bits |= on && valid[row * fg.patch_y + column + k] != 0 ? 1u << k : 0u;
    }
    lagrange_weights(float(w % fg.factor_y) / float(fg.factor_y), bits, wy);
    const uint n_v = fg.n_velocity, n_e = n_v * G;
    device const float* source = tile + row * n_e * fg.patch_y + column;
    device const float4* r0 = entry + i * n_e;
    device const float4* r1 = r0 + n_e;
    device const float4* base = klass + i * n_v;
    device const float4* step = klass + fg.n_nodes * n_v + i * n_v;
    float2 sum = offset[i];
    for (uint v = 0; v < n_v; ++v) {
        const float4 n0 = base[v];
        float3 change = t * step[v].xyz; // (re dN, im dN, dD)
        for (int c = 0; c < G && on; ++c) {
            const uint e = v * G + c;
            float delta = 0.0f;
            for (int k = 0; k < FINE_TAPS; ++k) {
                delta += wy[k] != 0.0f ? wy[k] * source[e * fg.patch_y + k] : 0.0f;
            }
            change += ((1.0f - t) * r0[e].xyz + t * r1[e].xyz) * delta;
        }
        sum += (change.xy * n0.z - n0.xy * change.z) / (n0.z * (n0.z + change.z));
    }
    chi[pixel] = sum;
}

// fine_chi on a slab of two intensity axes, for n_readouts tables at once: node (i, k) of
// (I_f, I_d) at weights (t, u), node index i n_defect + k, the rows bilinear in (t, u), and
// dN = t (1 - u) (N0(i+1, k) - N0) + u (1 - t) (N0(i, k+1) - N0) + t u (N0(i+1, k+1) - N0)
// + r(t, u) . delta (dD likewise), so that dN is 0 at a node. Per table [n_readouts]: entry
// [n][V g], klass [4][n][V] (N0, then the along, across and diagonal steps), offset [n]
// chi_ref(i, k) - chi_ref(0, 0), with n = n_nodes n_defect; intensity [2][fine_pixels]; chi
// [n_readouts][fine_pixels]. Grid (fine_y, band_rows).
kernel void fine_chi_grid(
    constant FineGeo& fg [[buffer(0)]], device const float* intensity [[buffer(1)]],
    device const int* runs [[buffer(2)]], device const float* tile [[buffer(3)]],
    device const uchar* valid [[buffer(4)]], device const float* nodes [[buffer(5)]],
    device const float* inverse_step [[buffer(6)]], device const float4* entry [[buffer(7)]],
    device const float4* klass [[buffer(8)]], device const float2* offset [[buffer(9)]],
    device float2* chi [[buffer(10)]], device const float* defect_nodes [[buffer(11)]],
    device const float* defect_inverse_step [[buffer(12)]], uint2 gid [[thread_position_in_grid]]) {
    const uint w = gid.x, row = gid.y;
    if (w >= fg.fine_y || row >= fg.band_rows) {
        return;
    }
    const uint u_row = fg.first_row + row, pixel = u_row * fg.fine_y + w;
    float t = 0.0f, u = 0.0f;
    const uint i = node_lookup(nodes, fg.n_nodes, inverse_step, intensity[pixel], t);
    const uint k = node_lookup(defect_nodes, fg.n_defect, defect_inverse_step,
                               intensity[fg.fine_pixels + pixel], u);
    const bool on = int(w) >= runs[2 * u_row] && int(w) < runs[2 * u_row + 1];
    const uint column = w / fg.factor_y;
    float wy[FINE_TAPS];
    uint bits = 0u;
    for (int j = 0; j < FINE_TAPS; ++j) {
        bits |= on && valid[row * fg.patch_y + column + j] != 0 ? 1u << j : 0u;
    }
    lagrange_weights(float(w % fg.factor_y) / float(fg.factor_y), bits, wy);
    const uint n_v = fg.n_velocity, n_e = n_v * G, n = fg.n_nodes * fg.n_defect;
    const uint node = i * fg.n_defect + k;
    const float w00 = (1.0f - t) * (1.0f - u), w10 = t * (1.0f - u), w01 = (1.0f - t) * u;
    const float w11 = t * u;
    device const float* source = tile + row * n_e * fg.patch_y + column;
    float2 sum[FINE_READOUTS];
    for (uint r = 0; r < fg.n_readouts; ++r) {
        sum[r] = offset[r * n + node];
    }
    for (uint v = 0; v < n_v; ++v) {
        float delta[G];
        for (int c = 0; c < G; ++c) {
            delta[c] = 0.0f;
            for (int j = 0; j < FINE_TAPS && on; ++j) {
                delta[c] += wy[j] != 0.0f ? wy[j] * source[(v * G + c) * fg.patch_y + j] : 0.0f;
            }
        }
        for (uint r = 0; r < fg.n_readouts; ++r) {
            device const float4* r00 = entry + (r * n + node) * n_e + v * G;
            device const float4* r01 = r00 + n_e;
            device const float4* r10 = r00 + fg.n_defect * n_e;
            device const float4* r11 = r10 + n_e;
            device const float4* row_klass = klass + 4 * r * n * n_v + node * n_v + v;
            const float4 n0 = row_klass[0];
            float3 change = w10 * row_klass[n * n_v].xyz + w01 * row_klass[2 * n * n_v].xyz +
                            w11 * row_klass[3 * n * n_v].xyz; // (re dN, im dN, dD)
            for (int c = 0; c < G && on; ++c) {
                change +=
                    (w00 * r00[c].xyz + w10 * r10[c].xyz + w01 * r01[c].xyz + w11 * r11[c].xyz) *
                    delta[c];
            }
            sum[r] += (change.xy * n0.z - n0.xy * change.z) / (n0.z * (n0.z + change.z));
        }
    }
    for (uint r = 0; r < fg.n_readouts; ++r) {
        chi[r * fg.fine_pixels + pixel] = sum[r];
    }
}
