// f64 FMA peak and STREAM triad, pthreads. Usage: peak <threads>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define NACC 12
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static long ITER = 1000000000 / NACC;
/* 4 doubles: NEON splits it into 2 registers, AVX2 holds it in one. */
typedef double v4d __attribute__((vector_size(32)));
static void* fma_thread(void* arg) {
    v4d acc[NACC];
    v4d m = {1.0000001, 1.0000001, 1.0000001, 1.0000001}, c = {1e-9, 1e-9, 1e-9, 1e-9};
    /* k + 1, not k: an accumulator that starts at 0 stays 0, and the compiler drops its FMA. */
    for (int k = 0; k < NACC; k++)
        acc[k] = (v4d){k + 1, k + 1, k + 1, k + 1};
    for (long i = 0; i < ITER; i++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < NACC; k++)
            acc[k] = acc[k] + acc[k] * c;
    }
    double s = 0;
    for (int k = 0; k < NACC; k++)
        s += acc[k][0] + acc[k][3];
    *(double*)arg = s;
    return NULL;
}
static size_t N = 1 << 25;
static double *A, *B, *C;
static int NT;
typedef struct {
    int id;
} targ;
static void* triad(void* p) {
    int id = ((targ*)p)->id;
    size_t lo = N * id / NT, hi = N * (id + 1) / NT;
    for (int r = 0; r < 10; r++)
        for (size_t i = lo; i < hi; i++)
            A[i] = B[i] + 3.0 * C[i];
    return NULL;
}
static void* init(void* p) {
    int id = ((targ*)p)->id;
    size_t lo = N * id / NT, hi = N * (id + 1) / NT;
    for (size_t i = lo; i < hi; i++) {
        A[i] = 0;
        B[i] = 1;
        C[i] = 2;
    }
    return NULL;
}
int main(int argc, char** argv) {
    NT = atoi(argv[1]);
    pthread_t th[64];
    double out[64];
    targ ta[64];
    double t = now();
    for (int i = 0; i < NT; i++)
        pthread_create(&th[i], 0, fma_thread, &out[i]);
    for (int i = 0; i < NT; i++)
        pthread_join(th[i], 0);
    t = now() - t;
    double fl = 2.0 * 4 * NACC * (double)ITER * NT;
    printf("threads %d  f64 FMA: %.1f GFLOP/s (%.3f s, chk %g)\n", NT, fl / t / 1e9, t, out[0]);
    A = aligned_alloc(64, N * 8);
    B = aligned_alloc(64, N * 8);
    C = aligned_alloc(64, N * 8);
    for (int i = 0; i < NT; i++) {
        ta[i].id = i;
        pthread_create(&th[i], 0, init, &ta[i]);
    }
    for (int i = 0; i < NT; i++)
        pthread_join(th[i], 0);
    t = now();
    for (int i = 0; i < NT; i++) {
        pthread_create(&th[i], 0, triad, &ta[i]);
    }
    for (int i = 0; i < NT; i++)
        pthread_join(th[i], 0);
    t = now() - t;
    printf("threads %d  STREAM triad (3x%zu MiB, 10 reps, 24 B/elem): %.1f GB/s\n", NT, N * 8 >> 20,
           10.0 * 24 * N / t / 1e9);
    return (int)A[5] & 0;
}
