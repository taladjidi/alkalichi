#ifndef ALKALICHI_CPU_SLAB_H
#define ALKALICHI_CPU_SLAB_H

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "alkalichi/backend.h"
#include "fft.h"
#include "slab_tables.h"

// State of one tier-2 plane slab operator (ak_slab_* in backend.h): the shared host tables
// (slab_tables.h) and the CPU transforms and scratch.

// One thread's scratch: g real rows of By and one band of BAND_WIDTH x Bx complex.
struct ThreadScratch {
    RealBuffer rows;
    ComplexBuffer band;
};

// Anonymous private mapping of `count` doubles, unmapped on destruction; data() is null on failure.
class Mapping {
  public:
    explicit Mapping(int64_t count) : bytes_(static_cast<std::size_t>(count) * sizeof(double)) {
        void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        data_ = p == MAP_FAILED ? nullptr : static_cast<double*>(p);
    }
    ~Mapping() {
        if (data_ != nullptr) {
            munmap(data_, bytes_);
        } else {
            // nothing mapped
        }
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    double* data() const { return data_; }
    std::size_t bytes() const { return bytes_; }

  private:
    std::size_t bytes_;
    double* data_ = nullptr;
};

struct Slab : SlabTables {
    std::vector<int32_t> node_index;   // [Wx][Wy] i n_defect + k, set by lookup_nodes (node_lookup)
    std::vector<double> node_weight;   // [Wx][Wy] t, of I_f's node i + 1
    std::vector<double> defect_weight; // [Wx][Wy] u, of I_d's node k + 1; empty with one axis
    ComplexBuffer spectrum;            // [g][Bx][half] of the class being applied
    std::vector<ThreadScratch> scratch;
    std::unique_ptr<BoxTransforms> transforms;
    // ak_slab_solve's Krylov vectors, kept for the next solve: its pages are faulted in already
    std::unique_ptr<Mapping> vectors;
    std::mutex busy; // serialises prepare, apply and solve on this slab
};

// The work of one box convolution on its rows (convolve_box): fill writes the input of box row x,
// [components][row_stride] with zeros off the mask segment; drain reads the convolved row of a row
// that has mask pixels. Both run on pool threads, one row per call.
class RowWork {
  public:
    virtual ~RowWork() = default;
    virtual void fill(int64_t x, double* rows) const = 0;
    virtual void drain(int64_t x, const double* rows) const = 0;
};

// Shared with the solver (slab_solve.cpp); defined in slab.cpp.
std::shared_ptr<Slab> find_slab(ak_slab id);
ak_status check_context_f64(const ak_context* ctx);
// min(ctx.n_threads, the pool's), at least 1.
int32_t apply_threads(const Slab& s, const ak_context& ctx);
// Doubles between the components of a scratch row (box_y rounded up to FFTW's alignment).
int64_t row_stride(const Slab& s);
// node_index, node_weight and defect_weight of every window pixel from the intensity [axes][Wx][Wy]
// (node_lookup on each axis); clears prepared.
void lookup_nodes(Slab& s, const double* intensity, int32_t threads);
// The node inverses at tau after lookup_nodes; sets prepared.
void finish_prepare(Slab& s, double tau, int32_t threads);
// ak_slab_prepare once the arguments are checked: the window's interpolation from the intensity
// [axes][Wx][Wy] and the node inverses; prepared is false until both are complete.
void prepare(Slab& s, const ak_context& ctx, double tau, const double* intensity);
// G * f of the first `components` fields in three blocked passes: rows (fill, r2c), column bands
// (multiplier), rows (c2r, drain). Adds the wall ms of each pass to stage_ms[0..2] unless null.
void convolve_box(const Slab& s, const RowWork& work, int64_t components, int32_t threads,
                  double* stage_ms);

#endif // ALKALICHI_CPU_SLAB_H
