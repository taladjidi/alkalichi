#ifndef ALKALICHI_CUDA_SLAB_H
#define ALKALICHI_CUDA_SLAB_H

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

#include "alkalichi/backend.h"
#include "device.h"
#include "lit_fft.h"
#include "slab_pixel.h"
#include "slab_tables.h"
#include "sweeps.h"
#include "wall.h"

// State of one tier-2 plane slab on the GPU (ak_slab_* of alkalichi/cuda.h): the shared host
// tables (native/cpu/slab_tables.h), their device copies, the complex box and its transforms, in
// float64 and in float32 (the float32 solve of AK_F32 and AK_MIXED). The box holds ceil(g / 2)
// complex fields, components 2f and 2f + 1 of a packed vector in the real and imaginary parts of
// field f: the multiplier is real and even, so one complex transform convolves two real
// components. On a reduced slab (ak_slab_reduction) the two have a multiplier each (lit_fft.h mix),
// and the wall's modes are added to the convolution (wall.h).

// The operator's passes, in order: stages 0-2 of ak_slab_report.stage_ms (AK_SLAB_STAGES).
constexpr int STAGE_PUMP = 0, STAGE_CONVOLVE = 1, STAGE_DRAIN = 2;
constexpr int STAGE_SETUP =
    AK_SLAB_STAGES + 1; // ak_slab_report.stage_ms: after the sweeps (backend.h)
static_assert(STAGE_DRAIN + 1 == AK_SLAB_STAGES, "stage_ms layout of the operator passes");
// Slots of a true residual's block sums (Sweeps.partial): |r|^2, then |drive|^2.
constexpr int64_t RESIDUAL_NORM = 0, RESIDUAL_DRIVE = 1;

// The per-pixel term weights of a slab of AK_DEFECT_WEIGHTS (slab_pixel.h Weighted), set by
// lookup_nodes: a_k at [2k][Wx][Wy], b_k at [2k + 1][Wx][Wy], in float64 and float32.
struct TermWeights {
    const double* wide = nullptr;
    const float* narrow = nullptr;
    int64_t stride = 0;            // Wx Wy
    int64_t terms = 0, n_base = 0; // K and the bases; n_base 0: no term weights
};

// The first n terms of window pixel w, `low` its node i's first term on a table of `size` entries
// per node and term, with the weights of the solve's precision T.
template <class T>
__device__ inline Weighted<T> weighted(const TermWeights& tw, const T* low, int64_t size, int64_t n,
                                       int64_t w) {
    if constexpr (std::is_same_v<T, float>) {
        return {low, tw.terms * size, size, n, tw.narrow + w, tw.stride};
    } else {
        return {low, tw.terms * size, size, n, tw.wide + w, tw.stride};
    }
}

// The window's interpolation (DeviceTables, set by lookup_nodes), as a kernel reads it.
struct WindowNodes {
    const int32_t* index = nullptr; // [Wx][Wy] flat node i n_defect + k; listed: [Wx][Wy][4] nodes
    const double* weight = nullptr; // [Wx][Wy] t, along the I_f nodes; null if listed
    const double* defect = nullptr; // [Wx][Wy] u, along the I_d nodes; listed: [Wx][Wy][4] weights;
                                    // null with one axis
    const float* narrow = nullptr;  // listed: the weights in float32
    int64_t n_defect = 1;           // I_d nodes; 1: one intensity axis, or listed nodes
    bool listed = false;            // AK_DEFECT_LISTED
};

// Whether a window pixel takes four nodes (native/cpu/slab_tables.h four_nodes); after the test for
// term weights.
__device__ inline bool four_nodes(const WindowNodes& at) { return at.listed || at.n_defect > 1; }

// Window pixel w's four table nodes on a slab of four_nodes, each node `size` entries of `table`
// (as native/cpu/slab_operator.cpp corners).
template <class T>
__device__ inline Corners<T> corners(const WindowNodes& at, const T* table, int64_t size,
                                     int64_t w) {
    if (!at.listed) {
        return bilinear(table + at.index[w] * size, at.n_defect * size, size,
                        static_cast<T>(at.weight[w]), static_cast<T>(at.defect[w]));
    } else if constexpr (std::is_same_v<T, float>) {
        return listed(table, size, at.index + CORNERS * w, at.narrow + CORNERS * w);
    } else {
        return listed(table, size, at.index + CORNERS * w, at.defect + CORNERS * w);
    }
}

// What every pixel kernel reads, by value.
struct Geometry {
    int64_t box_y = 0, plane = 0; // plane = Bx By
    int64_t window_x = 0, window_y = 0, offset_x = 0, offset_y = 0;
    int64_t pixels = 0, n_ground = 0, n_velocity = 0, fields = 0;
    int64_t n_table = 0; // columns of the thermal, readout and trace rows (SlabTables)
    double rate = 0.0;
    const int32_t* packed_of = nullptr; // [Bx][By] packed index of a box pixel, -1 off the mask
    const int32_t* box_of = nullptr;    // [P] box pixel of a packed index
    WindowNodes nodes;
    TermWeights terms; // AK_DEFECT_WEIGHTS: nodes.index is i K
};

// Device copies of the nodes (SlabTables nodes, defect_nodes; none on listed nodes) and the
// window's interpolation; the defect arrays are allocated with two intensity axes only, the term
// weights with AK_DEFECT_WEIGHTS only, four weights a pixel with AK_DEFECT_LISTED only.
struct DeviceTables {
    Device<double> nodes;
    Device<double> defect_nodes;  // [n_defect]
    Device<int32_t> node_index;   // [Wx][Wy], listed [Wx][Wy][4], set by prepare (lookup_nodes)
    Device<double> node_weight;   // [Wx][Wy]; none if listed
    Device<double> defect_weight; // [Wx][Wy] u, [2K][Wx][Wy] the term weights a_k, b_k, or
                                  // [Wx][Wy][4] the weights of listed nodes
    Device<float> narrow_weight;  // the term weights or the weights of listed nodes in float32
};

// Device copies of the class blocks (SlabTables generator, outside, inverse, inverse_outside) in
// real type T.
template <class T> struct Blocks {
    Device<T> generator, outside, inverse, inverse_outside;
};

// The window pixels of a slab of four nodes a pixel (four_nodes) whose M is the inverse of their
// own S (native/cpu/slab_tables.h PixelInverses): the poor cells of every class, set by
// finish_prepare, and the blocks of the classes invert_pixels last served. Empty on any other slab.
struct DevicePixelInverses {
    std::vector<uint8_t> poor; // [V][cells] 1: the pixels of the cell (SlabTables cells) take
                               // their own M
    int64_t first = 0;         // the first class served
    int64_t count = 0;         // blocks in use; 0: M is interpolated everywhere
    int64_t capacity = 0;      // blocks allocated
    Device<int32_t> slot;      // [classes][Wx][Wy] the pixel's block, -1: M is interpolated
    Device<double> wide;       // [g][g][capacity] column-major
    Device<float> narrow;      // wide rounded to float32
};

// The pixels of a class (or, radial, of every class) with their own M, as a kernel reads them:
// entry e of block b at entries[e stride + b], so that neighbouring pixels read neighbouring
// values.
template <class T> struct PixelBlocks {
    const int32_t* slot = nullptr; // [Wx][Wy] a class, null: every pixel interpolates M
    const T* entries = nullptr;    // [g][g][stride]
    int64_t stride = 0;
};

// The block of window pixel w's own M, -1 when M is interpolated (or w < 0).
template <class T> __device__ int64_t own_slot(const PixelBlocks<T>& own, int64_t w) {
    return w >= 0 && own.slot != nullptr ? own.slot[w] : -1;
}

// out = M in, M the block `slot`; row by row, each sum in a register.
template <int G, class T>
__device__ void matvec_own(int64_t g_, const PixelBlocks<T>& own, int64_t slot, const T* in,
                           T* out) {
    const int64_t g = width<G>(g_);
    for (int64_t i = 0; i < g; ++i) {
        const T* entry = own.entries + i * own.stride + slot;
        T sum = T(0);
        for (int64_t j = 0; j < g; ++j) {
            sum += entry[j * g * own.stride] * in[j];
        }
        out[i] = sum;
    }
}

// Class v's blocks on the device in T (as native/cpu/slab_tables.h class_at).
template <class T> struct ClassArrays {
    const T* generator; // [n_nodes][n_defect][g][g]
    const T* inverse;   // [n_nodes][n_defect][g][g]
    const T* outside;
    const T* inverse_outside;
    PixelBlocks<T> own;
};

// A cuFFT plan, destroyed with its owner.
struct FftPlan {
    cufftHandle handle = 0;
    bool made = false;
    FftPlan() = default;
    FftPlan(const FftPlan&) = delete;
    FftPlan& operator=(const FftPlan&) = delete;
    ~FftPlan();
};

// What the operator reads and writes in real type T: the class blocks, the box and its convolution
// with the multiplier, by the fused transforms of the mask's pixels (lit_fft.h) or, for a box they
// cannot take, by an in-place cuFFT plan (Z2Z for double, C2C for float; batch `fields`).
template <class T> struct Arithmetic {
    Blocks<T> blocks;
    Device<Complex<T>> box; // [fields][Bx][By]
    std::optional<LitTransform<T>> lit;
    Device<T> spectrum_weight; // cuFFT: [Bx][By] the multiplier on the full grid / (Bx By)
    Device<T> level_weight;    // cuFFT on a reduced slab: ReducedTables multiplier
    FftPlan plan;              // cuFFT
    Wall<T> wall;
};

struct Radial; // radial.cu

struct CudaSlab : SlabTables {
    int64_t fields = 0;                // 0 on a radial slab: no box
    Device<int32_t> packed_of, box_of; // Geometry
    Device<int2> packed_levels;        // [fields] on a reduced slab: the levels of its components
    DeviceTables device;
    Arithmetic<double> wide;
    Arithmetic<float> narrow;
    int64_t table_capacity = 0; // values of the generator and inverse tables; grows if listed
    DevicePixelInverses pixel_inverses;
    // ak_slab_solve's drive_table [V][n_nodes][n_defect][g] in both precisions and the p_th it was
    // formed for, kept for the next solve (solve.cu upload_drives)
    Device<double> wide_drive;
    Device<float> drive;             // class v's rows over drive_scale[v], per solve
    std::vector<double> drive_scale; // per class (solve.cu narrow_classes)
    std::shared_ptr<Radial> radial;  // a slab with a HODLR convolution (radial.h), else null
    std::vector<int64_t> window;     // the nodes the window reads (window_nodes), by finish_prepare
    std::mutex busy;                 // serialises the solves and fine readouts of this slab
};

// The slab's arithmetic in T.
template <class T> const Arithmetic<T>& arithmetic(const CudaSlab& s) {
    if constexpr (std::is_same_v<T, float>) {
        return s.narrow;
    } else {
        return s.wide;
    }
}

// Shared by slab.cu and solve.cu; defined in slab.cu.
std::shared_ptr<CudaSlab> find_slab(ak_slab id);
// ctx non-null (else AK_E_ARG), memory AK_DEVICE (else AK_E_DEVICE), precision AK_F64 or, with
// solve, AK_F32 or AK_MIXED too (else AK_E_SHAPE).
ak_status check_device_context(const ak_context* ctx, bool solve);
// The window's interpolation from the intensity [axes][Wx][Wy] (device) on the GPU (lookup_nodes),
// then finish_prepare.
void prepare(CudaSlab& s, const ak_context& ctx, double tau, const double* intensity);
// After the stream's work (the lookup): the inverses of the nodes the window reads (window_nodes,
// invert_window, as the CPU and Metal libraries) on min(ctx.n_threads, the pool's) host threads,
// then their device copies in both precisions; the other nodes keep an earlier tau's, or 0. With
// four nodes a pixel, then the cells whose interpolated M is poor (find_poor_cells).
void finish_prepare(CudaSlab& s, const ak_context& ctx, double tau);
// The rows of `block` values at `nodes` of the `tables` tables [n_nodes n_defect][block] that
// follow one another from `first`, as [tables][count][block], packed on `threads` host threads.
std::vector<double> packed_rows(const CudaSlab& s, const double* first, int64_t tables,
                                int64_t block, const std::vector<int64_t>& nodes, int32_t threads);
// Those packed rows into the device tables `wide` and, unless null, `narrow` (float32); the other
// rows keep their values. Waits for the stream.
void scatter_rows(const CudaSlab& s, const std::vector<double>& packed, int64_t block,
                  const std::vector<int64_t>& nodes, double* wide, float* narrow,
                  cudaStream_t stream);

// The pixel kernels' launchers (pixels.cu), on `stream`, asynchronous. T is the real type of the
// arithmetic (double or float); every deviation delta is float64.
Geometry geometry(const CudaSlab& s);
// The window's interpolation on the device (WindowNodes).
WindowNodes window_lookup(const CudaSlab& s);
// The slab's term weights on the device (TermWeights), n_base 0 unless AK_DEFECT_WEIGHTS.
TermWeights term_weights(const CudaSlab& s);
// node_index and node_weight (and defect_weight with two axes, the term weights with
// AK_DEFECT_WEIGHTS) of every window pixel from the intensity [axes][Wx][Wy] (device), as
// native/cpu/slab.cpp lookup_nodes. Listed nodes: node_index and the four weights read from it,
// Failure{AK_E_SHAPE} for a node outside the table (waits for the stream).
void lookup_nodes(CudaSlab& s, cudaStream_t stream, const double* intensity);
// The drive strength sqrt(sum_v |(S - S0) p_th|^2) [Wx][Wy] of every window pixel of a slab of
// four nodes a pixel, in float64 with S interpolated at the pixel (as native/cpu/slab_operator.h
// drive_strength): what tau weighs instead of the intensity; table (drive_table) and strength on
// the device; after lookup_nodes.
void drive_strength(const CudaSlab& s, cudaStream_t stream, const double* table, double* strength);
// s.pixel_inverses.poor of s.cells (number_cells) from the device's S and M at the nodes
// (slab_pixel.h poor_cell), no class served yet; waits for the stream.
void find_poor_cells(CudaSlab& s, cudaStream_t stream, double tau);
// The own M of the pixels in the poor cells of `classes` classes from class `first` on, in float64
// on the device (native/cpu/slab_tables.h invert_pixels); nothing where no cell is poor.
void invert_pixels(CudaSlab& s, cudaStream_t stream, double tau, int64_t first, int64_t classes);
// Class v's blocks in T on the device; its own-pixel blocks if invert_pixels served it last.
template <class T> ClassArrays<T> device_class(const CudaSlab& s, int64_t v);
// out = A M (scale y); stores x = M (scale y) in `stored` (not null). Marks the three passes on
// `clock` as stages 0, 1, 2 (AK_SLAB_STAGES).
template <class T>
void apply_operator(const CudaSlab& s, cudaStream_t stream, StageClock& clock, int64_t v,
                    const T* y, double scale, T* stored, T* out);
// delta = scale M y of class v in float64 (y in Y, promoted), or delta += scale M y with
// accumulate: the x = M y the pump pass stores, without the pump and the convolution (as
// native/cpu/slab_operator.h apply_preconditioner), scale that of the device problem. Returns
// |scale M y| (waits for the stream).
template <class Y>
double apply_preconditioner(const CudaSlab& s, cudaStream_t stream, Sweeps& sw, int64_t v,
                            const Y* y, double scale, double* delta, bool accumulate);
// |r| and the drive's |m (S - S0) p_th| of one true residual.
struct Residual {
    double norm;
    double drive;
};
// What one true residual pumps, and how it is timed.
template <class T, class O> struct ResidualTerms {
    const T*
        table; // [n_nodes][n_defect][g] D_k of class v (drive_table) on the device; null: no drive
    const O* rhs;      // a right-hand side added to r (the float32 corrections), or null
    bool direct;       // y is x itself: not preconditioned, nothing stored
    bool call;         // an operator call: timed as its passes, else as STAGE_SETUP
    bool negate;       // r = A M y - b (- rhs) instead (native/cpu/gmres_control.h's U_0)
    double unit = 1.0; // r is written in O over it (a correction's right-hand side, solve.cu)
};
// r = b - A M y of class v in one convolution in T, b = m G * [m (S - S0) p_th] never formed (as
// native/cpu/slab_operator.h ResidualRows): the drive plus the pump of x = M y (stored, unless
// direct), r = conv - x (+ rhs), negated with terms.negate, written in O over terms.unit. y null
// is y = 0: r = b,
// stored untouched. The norms are float64 sums of the values before their rounding to O; the
// block sums go through sw (rows >= blocks of the mask's pixels); waits for them.
template <class T, class O>
Residual true_residual(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Sweeps& sw,
                       int64_t v, const ResidualTerms<T, O>& terms, const T* y, T* stored, O* r);
// |m (S - S0) p_th| of every class in float64 from s.wide_drive, in one launch (the drive sums of
// the true residuals, without their convolutions); sw.slots >= V; waits for them.
std::vector<double> drive_norms(const CudaSlab& s, cudaStream_t stream, Sweeps& sw);
// Class v's rows of s.drive = its rows of s.wide_drive over scale, rounded to float32.
void narrow_drive(CudaSlab& s, cudaStream_t stream, int64_t v, double scale);
// Dwell time tau = <I, G * I> / <I, I> with I [Wx][Wy] (device) on the window and the mask, 0 for
// I = 0 (as native/cpu/slab_operator.h dwell_time; I the drive strength with four_nodes); waits for
// it.
double dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity);
// y = M^-1 delta / scale of class v in T (as native/cpu/slab_operator.h warm_start), scale that of
// the device problem.
template <class T>
void warm_start(const CudaSlab& s, cudaStream_t stream, int64_t v, double tau, const T* delta,
                double scale, T* y);
// warm_start of every class in one launch: delta and y [V][g][P], scales [V] on the device.
template <class T>
void warm_starts(const CudaSlab& s, cudaStream_t stream, double tau, const double* delta,
                 const double* scales, T* y);
// chi [Wx][Wy] complex interleaved of the deviation [V][g][P]; tables on the device.
void chi_readout(const CudaSlab& s, cudaStream_t stream, const ChiTables& tables,
                 const double* deviation, double* chi);
// chi [n][Wx][Wy] of a slab of listed nodes from n <= READOUTS_PER_PASS readouts side by side (as
// native/cpu/slab_operator.h listed_chi_readout); tables on the device.
void listed_chi_readout(const CudaSlab& s, cudaStream_t stream, const ChiTables& tables, int64_t n,
                        const double* deviation, double* chi);

#endif // ALKALICHI_CUDA_SLAB_H
