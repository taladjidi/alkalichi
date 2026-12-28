// float32 Metal kernels of the radial slab solve (native/metal/radial.cpp): every velocity class at
// once, in lockstep, on a convolution given as a HODLR matrix (ak_slab_medium convolution).
// Appended to slab.metal (its defines and helpers); the host also defines RADIAL_RESTART (the
// longest Krylov cycle), RADIAL_BLOCK (the largest coarse block g p), RADIAL_SIMDS (SIMD groups of
// the widest group), the class phases PHASE_RESIDUAL, PHASE_ARNOLDI, PHASE_UPDATE and PHASE_DONE,
// and the GEMM tile GEMM_ROWS, GEMM_COLUMNS (radial_control.h). A class vector is [g][P] (the ABI's
// packed order); the field the convolution reads is [rows][ncol], box pixel by class-major columns
// v g + a, its rows off the mask and columns past V g zero. Each class runs restarted
// right-preconditioned GMRES as native/cpu/slab_solve.cpp, its state (RadialClass) on the device: a
// kernel works on the classes in the phase it serves and skips the others, so that one command
// buffer holds a whole cycle. A correction solve (geo.correction) takes the drive as its right side
// b itself, not G * drive.

constant uint TILE = 8; // simdgroup_float8x8

struct RadialGeo {
    uint pixels, classes, n, ncol;          // P, V, n = g P, field columns (V g rounded up to 32)
    uint n_nodes, n_defect, block, restart; // block: coarse block pixels p (the first ones)
    uint max_cycles;
    uint correction; // 1: b = drive (a correction solve), 0: b = G * drive
    float rate;      // gamma_c, s^-1
    float stall;     // a cycle that leaves more than this times its first residual ends the class
    uint n_base;     // AK_DEFECT_WEIGHTS: the base terms M reads; 0: no term weights
    uint stride;     // window pixels Wx Wy: between the term weights a_0, b_0, a_1, ... and slots
    uint listed;     // 1: AK_DEFECT_LISTED
    uint exact;      // 1: `slot` gives some pixels their own M; 0: unread
};

// A class's GMRES state (radial.cpp RadialClass).
struct RadialClass {
    int phase, k, used, cycles, calls, pad;
    float atol, beta; // the stopping residual and the last true one
    float warm;       // a warm start's tau |d|: a first residual above it drops the start; 0: none
    float g[RADIAL_RESTART + 1]; // the rotated right-hand side
    float cs[RADIAL_RESTART], sn[RADIAL_RESTART];
    float r[RADIAL_RESTART * RADIAL_RESTART]; // the rotated Hessenberg, column k at r[j R + k]
};

struct Gemm {
    uint m, k, lda;                 // rows and inner size of A (row-major, lda floats per row)
    uint a_batch, b_batch, c_batch; // floats between batches; B and C have ncol per row
    uint b_xor;                     // B batch = batch ^ b_xor (a HODLR level's partner half)
    uint add;                       // C += A B, else C = A B
    int mode;                       // the phase whose classes the product serves
};

// (Interpolated M)_p y or S_p y of class v at window pixel w (node tables, as slab.metal
// matvec_pixel; `terms` weighted terms with AK_DEFECT_WEIGHTS).
inline void class_matvec(constant RadialGeo& geo, uint v, device const int* node_index,
                         device const float* node_weight, device const float* defect_weight,
                         device const float* table, uint terms, int w, thread const float* y,
                         thread float* out) {
    device const float* first = table + v * geo.n_nodes * geo.n_defect * GG;
    if (geo.n_base > 0) {
        matvec_terms(first + uint(node_index[w]) * GG, geo.n_defect * GG, defect_weight + w,
                     geo.stride, terms, y, out);
    } else if (geo.listed != 0 || geo.n_defect > 1) {
        const Corners c =
            corners_of(geo.listed, geo.n_defect, node_index, node_weight, defect_weight, w, GG);
        matvec_corners(first, c, y, out);
    } else {
        matvec_between(first + uint(node_index[w]) * GG, node_weight[w], y, out);
    }
}

// One pass of the operator over every class in phase `mode` (grid (P, V)): x = M in, M the pixel's
// own inverse (slot, exact: slab.h DeviceInverses) or the interpolated node inverses, field =
// (gamma_c + S) x, plus the drive in a residual of a slab solve. In: the basis vector V_k with the
// coarse block's entries E^-1 V_k (block_apply's qv) in an Arnoldi step, y in a residual.
kernel void
radial_pixels(constant RadialGeo& geo [[buffer(0)]], constant int& mode [[buffer(1)]],
              device const RadialClass* state [[buffer(2)]], device const int* rows [[buffer(3)]],
              device const int* windows [[buffer(4)]], device const int* node_index [[buffer(5)]],
              device const float* node_weight [[buffer(6)]],
              device const float* defect_weight [[buffer(7)]],
              device const float* inverse [[buffer(8)]],
              device const float* generator [[buffer(9)]], device const float* basis [[buffer(10)]],
              device const float* qv [[buffer(11)]], device const float* y [[buffer(12)]],
              device const float* drive [[buffer(13)]], device float* x [[buffer(14)]],
              device float* field [[buffer(15)]], device const int* slot [[buffer(16)]],
              device const float* exact [[buffer(17)]], uint2 gid [[thread_position_in_grid]]) {
    const uint p = gid.x, v = gid.y;
    if (p >= geo.pixels || v >= geo.classes || state[v].phase != mode) {
        return;
    }
    const uint at = v * geo.n + p, z = geo.block * G;
    float in[G], xv[G], pv[G];
    if (mode == PHASE_ARNOLDI) {
        device const float* vk = basis + (v * (geo.restart + 1) + uint(state[v].k)) * geo.n;
        for (int a = 0; a < G; ++a) {
            in[a] = p < geo.block ? qv[v * z + a * geo.block + p] : vk[a * geo.pixels + p];
        }
    } else {
        for (int a = 0; a < G; ++a) {
            in[a] = y[at + a * geo.pixels];
        }
    }
    const int w = windows[p];
    const int own = geo.exact != 0 ? slot[v * geo.stride + uint(w)] : -1;
    if (own >= 0) {
        matvec(exact + own * GG, in, xv);
    } else {
        class_matvec(geo, v, node_index, node_weight, defect_weight, inverse, geo.n_base, w, in,
                     xv);
    }
    class_matvec(geo, v, node_index, node_weight, defect_weight, generator, geo.n_defect, w, xv,
                 pv);
    device float* out = field + uint(rows[p]) * geo.ncol + v * G;
    for (int a = 0; a < G; ++a) {
        x[at + a * geo.pixels] = xv[a];
        const bool driven = mode == PHASE_RESIDUAL && geo.correction == 0;
        out[a] = pv[a] + geo.rate * xv[a] + (driven ? drive[at + a * geo.pixels] : 0.0f);
    }
}

// qv = E^-1 (V_k on the coarse block) of each class in an Arnoldi step: one group per class.
kernel void
radial_block(constant RadialGeo& geo [[buffer(0)]], device const RadialClass* state [[buffer(1)]],
             device const float* basis [[buffer(2)]], device const float* einv [[buffer(3)]],
             device float* qv [[buffer(4)]], uint v [[threadgroup_position_in_grid]],
             uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup float block[RADIAL_BLOCK];
    if (state[v].phase != PHASE_ARNOLDI) {
        return; // uniform over the group
    }
    const uint z = geo.block * G;
    device const float* vk = basis + (v * (geo.restart + 1) + uint(state[v].k)) * geo.n;
    for (uint f = t; f < z; f += threads) {
        block[f] = vk[(f / geo.block) * geo.pixels + f % geo.block];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* e = einv + v * z * z; // column-major
    for (uint i = t; i < z; i += threads) {
        float sum = 0.0f;
        for (uint f = 0; f < z; ++f) {
            sum += e[f * z + i] * block[f];
        }
        qv[v * z + i] = sum;
    }
}

// Whether a column tile of the field holds a class in phase `mode`.
inline bool tile_active(constant RadialGeo& geo, device const RadialClass* state, int mode,
                        uint column) {
    const uint last = min((column + GEMM_COLUMNS - 1) / G, geo.classes - 1);
    for (uint v = column / G; v <= last; ++v) {
        if (state[v].phase == mode) {
            return true;
        }
    }
    return false;
}

// C (+)= A B per batch (grid (ncol / 32, m / 64, batches), 4 SIMD groups of 16 x 32 each): one
// block of the HODLR product, on the column tiles whose classes are in phase q.mode.
kernel void radial_gemm(constant RadialGeo& geo [[buffer(0)]], constant Gemm& q [[buffer(1)]],
                        device const RadialClass* state [[buffer(2)]],
                        device const float* a [[buffer(3)]], device const float* b [[buffer(4)]],
                        device float* c [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint column = group.x * GEMM_COLUMNS, row = group.y * GEMM_ROWS + sg * 2 * TILE;
    if (column >= geo.classes * G || !tile_active(geo, state, q.mode, column)) {
        return;
    }
    a += group.z * q.a_batch + row * q.lda;
    b += (group.z ^ q.b_xor) * q.b_batch + column;
    c += group.z * q.c_batch + row * geo.ncol + column;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            if (q.add != 0) {
                simdgroup_load(acc[i][j], c + i * TILE * geo.ncol + j * TILE, geo.ncol);
            } else {
                acc[i][j] = make_filled_simdgroup_matrix<float, TILE, TILE>(0.0f);
            }
        }
    }
    for (uint k = 0; k < q.k; k += TILE) {
        simdgroup_float8x8 fa[2], fb[4];
        for (uint i = 0; i < 2; ++i) {
            simdgroup_load(fa[i], a + i * TILE * q.lda + k, q.lda);
        }
        for (uint j = 0; j < 4; ++j) {
            simdgroup_load(fb[j], b + k * geo.ncol + j * TILE, geo.ncol);
        }
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], c + i * TILE * geo.ncol + j * TILE, geo.ncol);
        }
    }
}

// The group's sum of `value` (every thread calls it; `scratch` holds RADIAL_SIMDS floats).
inline float group_sum(float value, threadgroup float* scratch, uint sg, uint lane, uint simds) {
    const float s = simd_sum(value);
    if (lane == 0) {
        scratch[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < simds; ++i) {
        total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// out[i] = conv (the field's entry of element i of class v) - x[i]: the operator's or the
// residual's last pass.
inline float convolved(constant RadialGeo& geo, device const int* rows, device const float* conv,
                       uint v, uint i) {
    const uint a = i / geo.pixels, p = i - a * geo.pixels;
    return conv[uint(rows[p]) * geo.ncol + v * G + a];
}

// The Givens rotations of Hessenberg column `col` (k + 2 entries) into class c's state; returns
// the residual estimate |g_{k+1}| (slab_solve.cpp's Arnoldi cycle).
inline float rotate(device RadialClass& c, thread float* col, int k) {
    for (int j = 0; j < k; ++j) {
        const float t = c.cs[j] * col[j] + c.sn[j] * col[j + 1];
        col[j + 1] = -c.sn[j] * col[j] + c.cs[j] * col[j + 1];
        col[j] = t;
    }
    const float r = sqrt(col[k] * col[k] + col[k + 1] * col[k + 1]);
    c.cs[k] = r > 0.0f ? col[k] / r : 1.0f;
    c.sn[k] = r > 0.0f ? col[k + 1] / r : 0.0f;
    col[k] = r;
    for (int j = 0; j <= k; ++j) {
        c.r[j * RADIAL_RESTART + k] = col[j];
    }
    c.g[k + 1] = -c.sn[k] * c.g[k];
    c.g[k] = c.cs[k] * c.g[k];
    return fabs(c.g[k + 1]);
}

// Arnoldi step k of each class in it (one group per class): w = x - conv = A M Q V_k into V_{k+1},
// one classical Gram-Schmidt pass, normalised; then the rotations and the stopping test.
kernel void
radial_arnoldi(constant RadialGeo& geo [[buffer(0)]], device RadialClass* state [[buffer(1)]],
               device const int* rows [[buffer(2)]], device float* basis [[buffer(3)]],
               device const float* x [[buffer(4)]], device const float* conv [[buffer(5)]],
               uint v [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
               uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[RADIAL_SIMDS * (RADIAL_RESTART + 1)];
    threadgroup float h[RADIAL_RESTART + 2];
    threadgroup float scratch[RADIAL_SIMDS];
    device RadialClass& c = state[v];
    if (c.phase != PHASE_ARNOLDI) {
        return; // uniform over the group
    }
    const int k = c.k;
    const uint n = geo.n, simds = (threads + SIMD - 1) / SIMD;
    device float* vs = basis + v * (geo.restart + 1) * n;
    device float* w = vs + (k + 1) * n;
    for (uint i = t; i < n; i += threads) {
        w[i] = x[v * n + i] - convolved(geo, rows, conv, v, i);
    }
    for (int j = 0; j <= k; ++j) {
        float dot = 0.0f;
        for (uint i = t; i < n; i += threads) {
            dot += vs[j * n + i] * w[i];
        }
        dot = simd_sum(dot);
        if (lane == 0) {
            partial[j * RADIAL_SIMDS + sg] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t <= uint(k)) {
        float sum = 0.0f;
        for (uint s = 0; s < simds; ++s) {
            sum += partial[t * RADIAL_SIMDS + s];
        }
        h[t] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float squares = 0.0f;
    for (uint i = t; i < n; i += threads) {
        float wi = w[i];
        for (int j = 0; j <= k; ++j) {
            wi -= h[j] * vs[j * n + i];
        }
        w[i] = wi;
        squares += wi * wi;
    }
    const float norm = sqrt(group_sum(squares, scratch, sg, lane, simds));
    const float scale = norm > 0.0f ? 1.0f / norm : 0.0f;
    for (uint i = t; i < n; i += threads) {
        w[i] *= scale;
    }
    if (t == 0) {
        float col[RADIAL_RESTART + 1];
        float before = norm * norm;
        for (int j = 0; j <= k; ++j) {
            col[j] = h[j];
            before += h[j] * h[j];
        }
        col[k + 1] = norm;
        const bool breakdown = norm <= FLT_EPSILON * sqrt(before);
        const float estimate = rotate(c, col, k);
        c.calls += 1;
        if (estimate <= c.atol || breakdown || !isfinite(estimate) || k + 1 == int(geo.restart)) {
            c.used = k + 1;
            c.phase = PHASE_UPDATE;
        } else {
            c.k = k + 1;
        }
    }
}

// y += Q V z, z = R^-1 g, of each class at the end of its cycle (one group per class); Q: the
// coarse block's entries of V z go through E^-1 (slab_solve.cpp correct_block).
kernel void
radial_update(constant RadialGeo& geo [[buffer(0)]], device RadialClass* state [[buffer(1)]],
              device const float* basis [[buffer(2)]], device const float* einv [[buffer(3)]],
              device float* y [[buffer(4)]], uint v [[threadgroup_position_in_grid]],
              uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup float zs[RADIAL_RESTART];
    threadgroup float block[RADIAL_BLOCK];
    device RadialClass& c = state[v];
    if (c.phase != PHASE_UPDATE) {
        return; // uniform over the group
    }
    const int used = c.used;
    if (t == 0) {
        for (int j = used - 1; j >= 0; --j) {
            float sum = c.g[j];
            for (int i = j + 1; i < used; ++i) {
                sum -= c.r[j * RADIAL_RESTART + i] * zs[i];
            }
            const float d = c.r[j * RADIAL_RESTART + j];
            zs[j] = d != 0.0f ? sum / d : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = geo.n, z = geo.block * G;
    device const float* vs = basis + v * (geo.restart + 1) * n;
    device float* yv = y + v * n;
    for (uint i = t; i < n; i += threads) {
        float u = 0.0f;
        for (int j = 0; j < used; ++j) {
            u += zs[j] * vs[j * n + i];
        }
        const uint a = i / geo.pixels, p = i - a * geo.pixels;
        if (p < geo.block) {
            block[a * geo.block + p] = u;
        } else {
            yv[i] += u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* e = einv + v * z * z; // column-major
    for (uint i = t; i < z; i += threads) {
        float sum = 0.0f;
        for (uint f = 0; f < z; ++f) {
            sum += e[f * z + i] * block[f];
        }
        yv[(i / geo.block) * geo.pixels + i % geo.block] += sum;
    }
    if (t == 0) {
        c.phase = PHASE_RESIDUAL;
    }
}

// The true residual r = b - A M y of each class in its residual pass (one group per class): conv
// - x, plus the drive in a correction solve. The class ends (delta = x) below its atol, after
// max_cycles cycles or when the cycle before stalled (geo.stall), else its next cycle starts
// from V_0 = r / |r|. A warm start's first residual above c.warm sets y = 0 and keeps the class in
// its residual pass, which the cycle's last kernel then forms from the cold start.
kernel void
radial_residual(constant RadialGeo& geo [[buffer(0)]], device RadialClass* state [[buffer(1)]],
                device const int* rows [[buffer(2)]], device float* basis [[buffer(3)]],
                device const float* x [[buffer(4)]], device const float* conv [[buffer(5)]],
                device const float* drive [[buffer(6)]], device float* y [[buffer(7)]],
                uint v [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                uint threads [[threads_per_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[RADIAL_SIMDS];
    device RadialClass& c = state[v];
    if (c.phase != PHASE_RESIDUAL) {
        return; // uniform over the group
    }
    const float atol = c.atol, previous = c.beta, warm = c.warm; // read before thread 0 writes
    const int cycles = c.cycles;
    const uint n = geo.n, simds = (threads + SIMD - 1) / SIMD;
    device float* v0 = basis + v * (geo.restart + 1) * n;
    float squares = 0.0f;
    for (uint i = t; i < n; i += threads) {
        const float given = geo.correction != 0 ? drive[v * n + i] : 0.0f;
        const float r = convolved(geo, rows, conv, v, i) - x[v * n + i] + given;
        v0[i] = r;
        squares += r * r;
    }
    const float beta = sqrt(group_sum(squares, scratch, sg, lane, simds));
    const bool dropped = warm > 0.0f && beta > warm; // GMRES stagnates from a start that far off
    const bool stalled = cycles > 0 && beta > geo.stall * previous;
    const bool ends = !dropped && (!(beta > atol) || cycles >= int(geo.max_cycles) || stalled);
    if (dropped) {
        for (uint i = t; i < n; i += threads) {
            y[v * n + i] = 0.0f;
        }
    } else if (!ends) {
        for (uint i = t; i < n; i += threads) {
            v0[i] /= beta;
        }
    }
    if (t == 0) {
        c.calls += 1;
        c.beta = beta;
        c.warm = 0.0f;
        if (ends) {
            c.phase = PHASE_DONE;
        } else if (dropped) {
            c.phase = PHASE_RESIDUAL; // the cold start's r = b, formed by the cycle's last pass
        } else {
            c.phase = PHASE_ARNOLDI;
            c.k = 0;
            c.cycles += 1;
            c.g[0] = beta;
        }
    }
}
