#ifndef ALKALICHI_CPU_FFT_H
#define ALKALICHI_CPU_FFT_H

#include <fftw3.h>

#include <cstddef>
#include <memory>

// FFTW plans of the blocked box convolution: 1D real rows of length By, then interleaved bands of
// up to BAND_WIDTH complex columns of length Bx gathered into contiguous scratch, so each transform
// reads contiguous memory. All single-threaded; the caller runs them on the pool. Double only.

constexpr int BAND_WIDTH = 8; // columns per band; 4 and 16 measured within noise or slower

// fftw_malloc'd memory, released by fftw_free; aligned for FFTW's SIMD.
struct FftwFree {
    void operator()(void* p) const noexcept { fftw_free(p); }
};
using RealBuffer = std::unique_ptr<double[], FftwFree>;
using ComplexBuffer = std::unique_ptr<fftw_complex[], FftwFree>;

// count elements, or nullptr if they cannot be had.
RealBuffer real_buffer(std::size_t count);
ComplexBuffer complex_buffer(std::size_t count);

// The plans of one box. Planned and destroyed under one lock (FFTW's planner is not
// thread-safe); the new-array execute functions below take none and may run on any thread.
class BoxTransforms {
  public:
    // Plans with FFTW_MEASURE on the given scratch, which it overwrites: a row of box_y doubles,
    // a spectrum row of box_y / 2 + 1 complex, a band of BAND_WIDTH * box_x complex, all from
    // real_buffer or complex_buffer. ok() is false if any plan failed.
    BoxTransforms(int box_x, int box_y, double* row, fftw_complex* spectrum_row,
                  fftw_complex* band);
    ~BoxTransforms();
    BoxTransforms(const BoxTransforms&) = delete;
    BoxTransforms& operator=(const BoxTransforms&) = delete;

    bool ok() const;
    // row (aligned) -> spectrum_row, r2c of box_y points.
    void row_forward(double* row, fftw_complex* spectrum_row) const;
    // spectrum_row -> row (aligned), c2r of box_y points; spectrum_row is destroyed.
    void row_inverse(fftw_complex* spectrum_row, double* row) const;
    // In place over a band [box_x][width] (aligned), 1 <= width <= BAND_WIDTH; width is
    // BAND_WIDTH or the remainder (box_y / 2 + 1) % BAND_WIDTH.
    void band_forward(fftw_complex* band, int width) const;
    void band_inverse(fftw_complex* band, int width) const;

  private:
    fftw_plan row_forward_ = nullptr, row_forward_unaligned_ = nullptr;
    fftw_plan row_inverse_ = nullptr, row_inverse_unaligned_ = nullptr;
    fftw_plan band_forward_ = nullptr, band_inverse_ = nullptr; // BAND_WIDTH columns
    fftw_plan rest_forward_ = nullptr, rest_inverse_ = nullptr; // the last, narrower band
    int rest_ = 0;
};

#endif // ALKALICHI_CPU_FFT_H
