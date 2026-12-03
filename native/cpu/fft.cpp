// Adapted from NLSE_tangui native/cpu/fft.cpp at 8d79b46 (GPL-3.0): planner lock, twin plans.
// Planning holds one lock (FFTW's planner is not thread-safe); execution takes none: the
// new-array execute is (https://www.fftw.org/fftw3_doc/Thread-safety.html).
#include "fft.h"

#include <pthread.h>

#include <mutex>

namespace {

constexpr unsigned PLANNER = FFTW_MEASURE; // ESTIMATE: column passes 5-25x slower in NLSE

std::mutex planner_lock;

// A fork mid-plan: the child takes the lock unowned (NLSE fft.cpp).
void lock_planner() { planner_lock.lock(); }
void unlock_planner() { planner_lock.unlock(); }

int register_fork_handlers() {
    static const int registered = pthread_atfork(lock_planner, unlock_planner, unlock_planner);
    return registered;
}

// width interleaved columns of n complex points, in place, stride width.
fftw_plan band_plan(int n, int width, fftw_complex* band, int sign, unsigned flags) {
    const int dims[1] = {n};
    return fftw_plan_many_dft(1, dims, width, band, nullptr, width, 1, band, nullptr, width, 1,
                              sign, flags);
}

// On FFTW's SIMD alignment (fftw_alignment_of 0), stricter than the ABI's (checks.h aligned).
bool simd_aligned(const void* p) {
    return fftw_alignment_of(static_cast<double*>(const_cast<void*>(p))) == 0;
}

void destroy(fftw_plan plan) {
    if (plan != nullptr) {
        fftw_destroy_plan(plan);
    } else {
        // never planned, or the plan failed
    }
}

} // namespace

RealBuffer real_buffer(std::size_t count) {
    return RealBuffer(static_cast<double*>(fftw_malloc(sizeof(double) * count)));
}

ComplexBuffer complex_buffer(std::size_t count) {
    return ComplexBuffer(static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * count)));
}

BoxTransforms::BoxTransforms(int box_x, int box_y, double* row, fftw_complex* spectrum_row,
                             fftw_complex* band) {
    (void)register_fork_handlers(); // nonzero only without memory: the lock still works
    std::lock_guard<std::mutex> hold(planner_lock);
    row_forward_ = fftw_plan_dft_r2c_1d(box_y, row, spectrum_row, PLANNER);
    row_forward_unaligned_ =
        fftw_plan_dft_r2c_1d(box_y, row, spectrum_row, PLANNER | FFTW_UNALIGNED);
    row_inverse_ = fftw_plan_dft_c2r_1d(box_y, spectrum_row, row, PLANNER);
    row_inverse_unaligned_ =
        fftw_plan_dft_c2r_1d(box_y, spectrum_row, row, PLANNER | FFTW_UNALIGNED);
    band_forward_ = band_plan(box_x, BAND_WIDTH, band, FFTW_FORWARD, PLANNER);
    band_inverse_ = band_plan(box_x, BAND_WIDTH, band, FFTW_BACKWARD, PLANNER);
    rest_ = (box_y / 2 + 1) % BAND_WIDTH;
    if (rest_ > 0) {
        rest_forward_ = band_plan(box_x, rest_, band, FFTW_FORWARD, PLANNER);
        rest_inverse_ = band_plan(box_x, rest_, band, FFTW_BACKWARD, PLANNER);
    } else {
        // every band is BAND_WIDTH wide
    }
}

BoxTransforms::~BoxTransforms() {
    std::lock_guard<std::mutex> hold(planner_lock);
    for (fftw_plan plan :
         {row_forward_, row_forward_unaligned_, row_inverse_, row_inverse_unaligned_, band_forward_,
          band_inverse_, rest_forward_, rest_inverse_}) {
        destroy(plan);
    }
}

bool BoxTransforms::ok() const {
    const bool rows = row_forward_ != nullptr && row_forward_unaligned_ != nullptr &&
                      row_inverse_ != nullptr && row_inverse_unaligned_ != nullptr;
    const bool bands = band_forward_ != nullptr && band_inverse_ != nullptr;
    const bool rest = rest_ == 0 || (rest_forward_ != nullptr && rest_inverse_ != nullptr);
    return rows && bands && rest;
}

void BoxTransforms::row_forward(double* row, fftw_complex* spectrum_row) const {
    fftw_execute_dft_r2c(simd_aligned(spectrum_row) ? row_forward_ : row_forward_unaligned_, row,
                         spectrum_row);
}

void BoxTransforms::row_inverse(fftw_complex* spectrum_row, double* row) const {
    fftw_execute_dft_c2r(simd_aligned(spectrum_row) ? row_inverse_ : row_inverse_unaligned_,
                         spectrum_row, row);
}

void BoxTransforms::band_forward(fftw_complex* band, int width) const {
    fftw_execute_dft(width == BAND_WIDTH ? band_forward_ : rest_forward_, band, band);
}

void BoxTransforms::band_inverse(fftw_complex* band, int width) const {
    fftw_execute_dft(width == BAND_WIDTH ? band_inverse_ : rest_inverse_, band, band);
}
