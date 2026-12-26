#ifndef ALKALICHI_CPU_PANEL_LU_H
#define ALKALICHI_CPU_PANEL_LU_H

// LU factorisation with partial pivoting of a column-major n x n matrix, in place, on the calling
// thread: the factors and pivots of small_getrf (small.h; small_getrs solves with them), by panels
// of columns, for the larger blocks (n of 100 and more). piv[k] is the row swapped with row k,
// 0-based. Returns 0, or k + 1 when the pivot of column k is exactly zero (the panels stop there).
// On macOS it is Accelerate's dgetrf where ak_cpu_set_lapack bound it, unless
// ALKALICHI_CPU_BASELINE=1 (isa.h) (AMX beats the panels from n = 75 up on an M3 Max: 38 against 87
// us at n = 128, 61 against 133 at 150, 128 against 503 at 240). Not elsewhere: scipy's LAPACK is
// OpenBLAS there, which from n = 150 up wakes a thread per core outside the pool: 268 against 21 ms
// a slab of 4096 radial nodes (Ryzen 3 4100, 2026-12-26).
int panel_getrf(int n, double* a, int* piv);

#endif // ALKALICHI_CPU_PANEL_LU_H
