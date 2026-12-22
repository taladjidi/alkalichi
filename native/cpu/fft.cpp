// Adapted from NLSE_tangui native/cpu/fft.cpp at 8d79b46 (GPL-3.0): planner lock.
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

} // namespace

void FftPlanFree::operator()(fftw_plan plan) const noexcept {
    std::lock_guard<std::mutex> hold(planner_lock);
    fftw_destroy_plan(plan);
}

FftPlan band_plan(int n, int width, double* re, double* im) {
    (void)register_fork_handlers(); // nonzero only without memory: the lock still works
    std::lock_guard<std::mutex> hold(planner_lock);
    const fftw_iodim points{n, 2 * width, 2 * width}, columns{width, 1, 1};
    return FftPlan(fftw_plan_guru_split_dft(1, &points, 1, &columns, re, im, re, im, PLANNER));
}

RealBuffer real_buffer(std::size_t count) {
    return RealBuffer(static_cast<double*>(fftw_malloc(sizeof(double) * count)));
}

ComplexBuffer complex_buffer(std::size_t count) {
    return ComplexBuffer(static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * count)));
}

BoxTransforms::BoxTransforms(int box_y, double* row, fftw_complex* spectrum_row) {
    (void)register_fork_handlers();
    std::lock_guard<std::mutex> hold(planner_lock);
    forward_.reset(fftw_plan_dft_r2c_1d(box_y, row, spectrum_row, PLANNER));
    inverse_.reset(fftw_plan_dft_c2r_1d(box_y, spectrum_row, row, PLANNER));
}

bool BoxTransforms::ok() const { return forward_ != nullptr && inverse_ != nullptr; }

void BoxTransforms::row_forward(double* row, fftw_complex* spectrum_row) const {
    fftw_execute_dft_r2c(forward_.get(), row, spectrum_row);
}

void BoxTransforms::row_inverse(fftw_complex* spectrum_row, double* row) const {
    fftw_execute_dft_c2r(inverse_.get(), spectrum_row, row);
}
