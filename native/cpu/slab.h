#ifndef ALKALICHI_CPU_SLAB_H
#define ALKALICHI_CPU_SLAB_H

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "alkalichi/backend.h"
#include "columns.h"
#include "fft.h"
#include "hierarchical.h"
#include "slab_tables.h"

// State of one tier-2 plane slab operator (ak_slab_* in backend.h): the shared host tables
// (slab_tables.h) and the CPU transforms and scratch.

// Independent partial sums of a dot product: 4 NEON or 2 AVX2 FMA chains.
constexpr int64_t DOT_LANES = 8;

// One thread's scratch: g real rows of By and the columns' (column_scratch).
struct ThreadScratch {
    RealBuffer rows;
    ComplexBuffer band;
};

// The buffers one convolve_box call writes: a scratch slot per thread of the call and, with a
// matrix convolution, pass 2's input and output, [rows][dense_width] pixel-major by box pixel,
// and the sends' scratch (hierarchical.h).
struct Workspace {
    std::vector<ThreadScratch> scratch;
    RealBuffer dense_in, dense_out, sent;
    // [2][g][Bx][q] on a reduced slab: the fields' products with wall_y per row, then the wall's
    // part of the output on wall_y
    RealBuffer wall;
};

// Anonymous private mapping of `bytes` bytes (page-aligned), unmapped on destruction; data() is
// null on failure.
class Mapping {
  public:
    explicit Mapping(std::size_t bytes) : bytes_(bytes) {
        void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        data_ = p == MAP_FAILED ? nullptr : p;
    }
    ~Mapping() {
        if (data_ != nullptr) {
            munmap(data_, bytes_);
        }
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    void* data() const { return data_; }
    std::size_t bytes() const { return bytes_; }

  private:
    std::size_t bytes_;
    void* data_ = nullptr;
};

struct Slab : SlabTables {
    std::vector<int32_t> node_index; // [Wx][Wy] i n_defect + k, set by lookup_nodes (node_lookup);
                                     // listed nodes: [Wx][Wy][4] the nodes
    std::vector<double> node_weight; // [Wx][Wy] t, of I_f's node i + 1; empty if listed
    std::vector<double> defect_weight; // [Wx][Wy] u, of I_d's node k + 1; empty with one axis;
                                       // AK_DEFECT_WEIGHTS: [2K][Wx][Wy] the term weights; listed
                                       // nodes: [Wx][Wy][4] their weights
    // [g][columns.lit][padded_columns] of the class being applied, box rows from lit_first on (FFT)
    ComplexBuffer spectrum;
    ColumnPlan columns; // along x; lit: the box rows from the first to the last with a mask pixel
    int64_t lit_first = 0;
    std::vector<double> column_weight; // the multiplier as band_weight; empty with a matrix one
    std::vector<std::vector<double>> level_weight; // [L] band_weight of each reduction level
    Workspace buffers;                             // one scratch slot per pool thread
    // ak_slab_solve's lanes (a matrix convolution only): one scratch slot each, made by the first
    // solve on that many lanes
    std::vector<Workspace> lanes;
    std::unique_ptr<BoxTransforms> transforms; // null with a matrix convolution
    bool dense = false; // a matrix convolution (ak_slab_medium convolution, HODLR)
    Hierarchical convolution;
    std::vector<double> weight; // [Bx][By] area weight of the dwell time; empty: 1
    // Box index of each pixel of ak_slab_solve's coarse block (ak_slab_medium block), in packed
    // order: all < convolution.leaf; empty: no block.
    std::vector<int64_t> block;
    // ak_slab_solve's Krylov vectors, one set per lane, kept for the next solve: its pages are
    // faulted in already
    std::unique_ptr<Mapping> vectors;
    // ak_slab_solve's class starts (class_starts.h; no matrix convolution), kept likewise
    std::unique_ptr<Mapping> starts;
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
    // On a reduced slab: convolve with G itself instead of R_l (the dwell time).
    virtual bool plain() const { return false; }
};

// sum a[e] b[e] over [begin, end) in DOT_LANES partial sums, added in a fixed order; a float a (a
// basis vector of slab_solve.cpp) is widened.
template <class A> double dot(const A* a, const double* b, int64_t begin, int64_t end) {
    double lanes[DOT_LANES] = {};
    int64_t e = begin;
    for (; e + DOT_LANES <= end; e += DOT_LANES) {
        for (int64_t l = 0; l < DOT_LANES; ++l) {
            lanes[l] += static_cast<double>(a[e + l]) * b[e + l];
        }
    }
    double sum = 0.0;
    for (int64_t l = 0; l < DOT_LANES; ++l) {
        sum += lanes[l];
    }
    for (; e < end; ++e) {
        sum += static_cast<double>(a[e]) * b[e];
    }
    return sum;
}

// out = {a . b, a . c} over [begin, end), a read once.
template <class A>
void dot_pair(const A* a, const double* b, const double* c, int64_t begin, int64_t end,
              double* out) {
    double first[DOT_LANES] = {}, second[DOT_LANES] = {};
    int64_t e = begin;
    for (; e + DOT_LANES <= end; e += DOT_LANES) {
        for (int64_t l = 0; l < DOT_LANES; ++l) {
            const double x = static_cast<double>(a[e + l]);
            first[l] += x * b[e + l];
            second[l] += x * c[e + l];
        }
    }
    out[0] = out[1] = 0.0;
    for (int64_t l = 0; l < DOT_LANES; ++l) {
        out[0] += first[l];
        out[1] += second[l];
    }
    for (; e < end; ++e) {
        out[0] += static_cast<double>(a[e]) * b[e];
        out[1] += static_cast<double>(a[e]) * c[e];
    }
}

// Shared with the solver (slab_solve.cpp); defined in slab.cpp.
std::shared_ptr<Slab> find_slab(ak_slab id);
ak_status check_context_f64(const ak_context* ctx);
// min(ctx.n_threads, the pool's), at least 1.
int32_t apply_threads(const Slab& s, const ak_context& ctx);
// Grows s.lanes to `count` workspaces of one scratch slot each, for a slab with a matrix
// convolution: false if memory cannot be had.
bool grow_lanes(Slab& s, int64_t count);
// Doubles between the components of a scratch row (box_y rounded up to FFTW's alignment).
int64_t row_stride(const Slab& s);
// node_index, node_weight and defect_weight of every window pixel from the intensity [axes][Wx][Wy]
// (node_lookup on each axis; AK_DEFECT_WEIGHTS: on axis 0, then the 2K weight axes copied; listed
// nodes: copied, after check_listed); clears prepared.
void lookup_nodes(Slab& s, const double* intensity, int32_t threads);
// The node inverses at tau of the nodes the window interpolates, after lookup_nodes; sets prepared.
void finish_prepare(Slab& s, double tau, int32_t threads);
// ak_slab_prepare once the arguments are checked: the window's interpolation from the intensity
// [axes][Wx][Wy] and the node inverses; prepared is false until both are complete.
void prepare(Slab& s, const ak_context& ctx, double tau, const double* intensity);
// G * f (R_l f on a reduced slab, unless work.plain()) of the first `components` fields in three
// blocked passes: rows (fill, r2c), column bands (columns.h), rows (c2r, drain); with a matrix
// convolution rows (fill), the HODLR product
// (sends, then blocks of output pixels), rows (drain). Writes the buffers of w, which holds a
// scratch slot per thread. Adds the wall ms of each pass to stage_ms[0..2] unless null.
void convolve_box(const Slab& s, const Workspace& w, const RowWork& work, int64_t components,
                  int32_t threads, double* stage_ms);

#endif // ALKALICHI_CPU_SLAB_H
