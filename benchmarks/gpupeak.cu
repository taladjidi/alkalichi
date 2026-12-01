// GPU FMA peak (f64 and f32) and copy bandwidth
#include <cstdio>
template <typename T> __global__ void fma_k(T* out, int iters) {
    T a[8];
    T m = (T)1.0000001, c = (T)1e-9;
    for (int k = 0; k < 8; k++)
        a[k] = threadIdx.x + k;
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int k = 0; k < 8; k++)
            a[k] = fma(a[k], m, c);
    }
    T s = 0;
    for (int k = 0; k < 8; k++)
        s += a[k];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void triad(double* a, const double* b, const double* c, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        a[i] = b[i] + 3.0 * c[i];
}
template <typename T> void run(const char* name, int iters) {
    int blocks = 20 * 64, threads = 256;
    T* o;
    cudaMalloc(&o, blocks * threads * sizeof(T));
    fma_k<T><<<blocks, threads>>>(o, 10);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    fma_k<T><<<blocks, threads>>>(o, iters);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    double fl = 2.0 * 8 * iters * (double)blocks * threads;
    printf("%s FMA: %.1f GFLOP/s (%.2f ms)\n", name, fl / ms / 1e6, ms);
    cudaFree(o);
}
int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("%s SMs %d\n", p.name, p.multiProcessorCount);
    run<double>("f64", 20000);
    run<float>("f32", 200000);
    size_t n = 1 << 26;
    double *a, *b, *c;
    cudaMalloc(&a, n * 8);
    cudaMalloc(&b, n * 8);
    cudaMalloc(&c, n * 8);
    triad<<<1024, 256>>>(a, b, c, n);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 10; r++)
        triad<<<1024, 256>>>(a, b, c, n);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("triad (3x512 MiB f64): %.1f GB/s\n", 10.0 * 24 * n / ms / 1e6);
}
