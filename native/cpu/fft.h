#ifndef ALKALICHI_CPU_FFT_H
#define ALKALICHI_CPU_FFT_H

#include <fftw3.h>

#include <cstddef>
#include <memory>
#include <type_traits>

// FFTW plans of the rows of the box convolution, real of length By; its columns are columns.h's.
// Single-threaded; the caller runs them on the pool. Double only. Planned and destroyed under one
// lock (FFTW's planner is not thread-safe); execution takes none and may run on any thread.

// fftw_malloc'd memory, released by fftw_free; aligned for FFTW's SIMD.
struct FftwFree {
    void operator()(void* p) const noexcept { fftw_free(p); }
};
using RealBuffer = std::unique_ptr<double[], FftwFree>;
using ComplexBuffer = std::unique_ptr<fftw_complex[], FftwFree>;

// count elements, or nullptr if they cannot be had.
RealBuffer real_buffer(std::size_t count);
ComplexBuffer complex_buffer(std::size_t count);

struct FftPlanFree {
    void operator()(fftw_plan plan) const noexcept;
};
using FftPlan = std::unique_ptr<std::remove_pointer_t<fftw_plan>, FftPlanFree>;
// The transforms of `width` columns of n points in place (FFTW_MEASURE; overwrites the band), the
// real parts at re[k][2 width] and the imaginary at im; null if FFTW has none. Forward; with im and
// re swapped, back. It runs on bands of the same alignment with the same im - re.
FftPlan band_plan(int n, int width, double* re, double* im);

// The rows' plans of one box.
class BoxTransforms {
  public:
    // Plans with FFTW_MEASURE on the given scratch, which it overwrites: a row of box_y doubles and
    // a spectrum row of box_y / 2 + 1 complex, from real_buffer and complex_buffer. ok() is false
    // if any plan failed.
    BoxTransforms(int box_y, double* row, fftw_complex* spectrum_row);

    bool ok() const;
    // Both arrays aligned for FFTW's SIMD, as every row of row_stride and of padded_columns is.
    // row -> spectrum_row, r2c of box_y points.
    void row_forward(double* row, fftw_complex* spectrum_row) const;
    // spectrum_row -> row, c2r of box_y points; spectrum_row is destroyed.
    void row_inverse(fftw_complex* spectrum_row, double* row) const;

  private:
    FftPlan forward_, inverse_;
};

#endif // ALKALICHI_CPU_FFT_H
