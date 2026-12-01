// Batched 8x8 complex64 solve A x = b, one system per thread, Gaussian
// elimination with partial pivoting. Complex numbers are float2 (re, im),
// same layout as numpy/JAX/torch complex64.
#include <metal_stdlib>
using namespace metal;

constant uint N = 8;

inline float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 cdiv(float2 a, float2 b) { return float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b); }

kernel void solve8(device const float2* A [[buffer(0)]],
                   device const float2* b [[buffer(1)]],
                   device float2* x [[buffer(2)]],
                   constant uint& nb [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= nb) return;
    float2 M[N][N + 1];
    for (uint r = 0; r < N; ++r) {
        for (uint c = 0; c < N; ++c) M[r][c] = A[i * N * N + r * N + c];
        M[r][N] = b[i * N + r];
    }
    for (uint k = 0; k < N; ++k) {
        uint p = k;
        for (uint r = k + 1; r < N; ++r)
            if (dot(M[r][k], M[r][k]) > dot(M[p][k], M[p][k])) p = r;
        for (uint c = k; c <= N; ++c) { float2 t = M[k][c]; M[k][c] = M[p][c]; M[p][c] = t; }
        for (uint r = k + 1; r < N; ++r) {
            float2 f = cdiv(M[r][k], M[k][k]);
            for (uint c = k; c <= N; ++c) M[r][c] -= cmul(f, M[k][c]);
        }
    }
    float2 xs[N];
    for (int r = N - 1; r >= 0; --r) {
        float2 s = M[r][N];
        for (uint c = r + 1; c < N; ++c) s -= cmul(M[r][c], xs[c]);
        xs[r] = cdiv(s, M[r][r]);
    }
    for (uint r = 0; r < N; ++r) x[i * N + r] = xs[r];
}
