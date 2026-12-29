#ifndef ALKALICHI_CPU_SLAB_TABLES_H
#define ALKALICHI_CPU_SLAB_TABLES_H

#include <chrono>
#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"

// The host side of a tier-2 plane slab (ak_slab_* in backend.h) that the CPU slab (slab.h), the
// CUDA slab (native/cuda/slab.h) and the Metal slab (native/metal/slab.h) share: argument checks,
// the mask's row segments and the tables. Matrices are stored column-major per g x g block,
// class-major: [V][n_nodes][n_defect][g][g], so that a class's table is contiguous and A y is a sum
// of contiguous columns. One intensity axis is n_defect = 1; with two, node (i, k) of I_f node i
// and I_d node k is block i n_defect + k. Listed nodes (AK_DEFECT_LISTED) are n_defect = 1.

constexpr int32_t MAX_GROUND = 32; // ground states per class at most: the pixel kernels' stack
constexpr int64_t ROW_CHUNK = 1;   // box rows per pool task: the work per row varies with the mask
constexpr int64_t DWELL_SUMS = 2;  // per box row (CUDA: per block): spread <I, G * I>, then <I, I>
constexpr int64_t RESIDUAL_SUMS = 2; // ResidualRows sums per box row: |r|^2, then |drive|^2
constexpr int64_t CORNERS = 4;       // table nodes per pixel of a slab of two axes or listed nodes
constexpr double MS = 1e3;           // ms per s

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
    return MS * std::chrono::duration<double>(Clock::now() - start).count();
}

// The terms of one ak_combine, copied (CPU: out may alias an array, never the copies) or passed by
// value (CUDA).
struct Terms {
    const double* arrays[AK_COMBINE_MAX_TERMS];
    double coefficients[AK_COMBINE_MAX_TERMS];
    int32_t count;
};

// Mask segment [start, end) of one box row and the packed index of its first pixel.
struct RowSpan {
    int64_t start = 0, end = 0, packed = 0;
};

// ak_slab_reduction, copied: n_levels = 0 without one.
struct ReducedTables {
    int64_t n_levels = 0, n_modes = 0;
    std::vector<int32_t> level;     // [g]
    std::vector<double> multiplier; // [L][Bx][half], times 1 / (Bx By)
    std::vector<double> wall_x;     // [Bx][q]
    std::vector<double> wall_y;     // [q][By]
    std::vector<double> wall_core;  // [L][q^2][q^2]
    std::vector<double> drive;      // [V][n_nodes][n_defect][g], as drive_table
};

// The distinct sets of four nodes the window pixels take (number_cells).
struct PixelCells {
    std::vector<int32_t> cell;  // [Wx][Wy] the pixel's cell
    std::vector<int32_t> first; // [cells] the first window pixel of each
};

struct SlabTables {
    // fixed by ak_slab_create
    int64_t box_x = 0, box_y = 0, half = 0; // half = box_y / 2 + 1
    int64_t window_x = 0, window_y = 0, offset_x = 0, offset_y = 0;
    int64_t n_velocity = 0, n_ground = 0, n_nodes = 0, pixels = 0; // pixels = P
    int64_t n_table = 0;  // columns of the thermal, readout and trace rows: g, g + 1 if reduced
    int64_t n_defect = 1; // I_d nodes; 1: one intensity axis; AK_DEFECT_WEIGHTS: the terms K
    bool weights = false; // ak_slab_medium defect_mode AK_DEFECT_WEIGHTS
    bool listed = false;  // AK_DEFECT_LISTED: n_nodes changes with ak_slab_set_tables
    int64_t n_base = 1; // terms whose drive subtracts S0 and that M reads: n_defect unless weights
    double rate = 0.0;
    std::vector<RowSpan> rows;        // [Bx]
    std::vector<double> multiplier;   // [Bx][half], times 1 / (Bx By)
    std::vector<double> generator;    // [V][n_nodes][n_defect][g][g] S, column-major blocks
    std::vector<double> outside;      // [V][g][g] S0, column-major blocks
    std::vector<double> nodes;        // [n_nodes] table intensities I_k, W/m^2; empty if listed
    std::vector<double> defect_nodes; // [n_defect] I_d nodes, W/m^2; empty with one axis
    ReducedTables reduced;            // ak_slab_medium reduction
    // set by ak_slab_prepare
    bool prepared = false;
    std::vector<double> inverse;         // [V][n_nodes][n_defect][g][g] (1 - tau S_k)^-1, as S
    std::vector<double> inverse_outside; // [V][g][g] (1 - tau S0)^-1
    PixelCells cells;                    // of a slab of four nodes a pixel (four_nodes)
    // ak_slab_solve's drive_table and the p_th it was formed for, kept for the next solve
    std::vector<double> drives, drives_thermal;
};

// Whether a pixel takes four table nodes (slab_pixel.h Corners): a slab of two intensity axes or of
// listed nodes. tau is then the drive map's, and M a pixel's own inverse in poor cells.
inline bool four_nodes(const SlabTables& s) { return s.listed || (s.n_defect > 1 && !s.weights); }
// Intensity axes [axes][Wx][Wy] of ak_slab_prepare and ak_slab_problem.
int64_t intensity_axes(const SlabTables& s);

// packed_of[x][j] = packed index of box pixel (x, j), -1 off the mask segment of row x.
std::vector<int32_t> packed_indices(const SlabTables& s);
// The box pixel of each packed index: the inverse of packed_indices.
std::vector<int32_t> box_indices(const SlabTables& s);

// The scaled rfft2 multiplier [Bx][half] on the full grid [Bx][By]: m(x, j) for j < half, else
// the even extension m(-x mod Bx, By - j).
std::vector<double> full_multiplier(const SlabTables& s);

// D_k = (S_k - S0) p_th of every class v and node k, [V][n_nodes][n_defect][g], in float64: every
// drive interpolates these (slab_pixel.h drive), the float32 ones narrowed, so its rounding is
// relative to D, not to S0 p_th, which cancels where S ~ S0 (a weak beam). A slope term
// (AK_DEFECT_WEIGHTS, k >= n_base) takes S_k p_th.
std::vector<double> drive_table(const SlabTables& s, const double* thermal);
// drive_table at p_th thermal, formed again only when p_th differs from the last solve's; a
// reduced slab's own drive.
const std::vector<double>& slab_drives(SlabTables& s, const double* thermal);

// D = (S_k - S0) p_th, a slope term S_k p_th (drive_table), of class v and flat node k into d [g].
void node_drive(const SlabTables& s, const double* thermal, int64_t v, int64_t k, double* d);

// One class's tables, column-major g x g blocks: S and M at the nodes, S0 and M0; with `slot`, also
// the M of single pixels (PixelInverses).
struct ClassTables {
    const double* generator; // [n_nodes][n_defect][g][g]
    const double* inverse;   // [n_nodes][n_defect][g][g]
    const double* outside;
    const double* inverse_outside;
    const int32_t* slot = nullptr; // [Wx][Wy], null: every pixel interpolates M
    const double* exact = nullptr; // [count][g][g]
};

// The readout of chi on the window: per node and class, sum_c readout_c F_c / sum_c trace_c F_c.
struct ChiTables {
    const double* thermal; // [g] p_th
    const double* readout; // [n_nodes][n_defect][V][g] complex, interleaved (re, im)
    const double* trace;   // [n_nodes][n_defect][V][g]
};

// Entries of one class's block in the generator and inverse tables.
inline int64_t class_block(const SlabTables& s) {
    return s.n_nodes * s.n_defect * s.n_ground * s.n_ground;
}

// Class v's tables in the [V][...] tables that start at `first` (host or device copies).
inline ClassTables class_at(const SlabTables& s, int64_t v, ClassTables first) {
    const int64_t gg = s.n_ground * s.n_ground, block = class_block(s);
    return {first.generator + v * block, first.inverse + v * block, first.outside + v * gg,
            first.inverse_outside + v * gg};
}

// ak_slab_set_tables's host part: AK_E_ARG null generator or nodes, AK_E_ALIGN either off the ABI
// alignment, AK_E_SHAPE a reduced slab (whose drive would no longer be the generator's), a negative
// count or a node outside the table, all before any write; else the blocks of the given nodes
// replaced, the kept drives updated there (drives_thermal cleared if the host keeps none) and
// prepared false (the next prepare inverts the new nodes). Null nodes on a slab of listed nodes:
// the whole table and n_nodes = count (AK_E_SHAPE for count < 1) replaced, the drives cleared.
ak_status set_generator(SlabTables& s, const double* generator, const int64_t* nodes,
                        int64_t count);
// ak_slab_create's checks and copies: AK_E_ARG, AK_E_ALIGN or AK_E_SHAPE as backend.h, else the
// sizes, the mask's row segments, the scaled multiplier (none with a convolution) and the
// column-major tables. A medium with a convolution or a weight is AK_E_ARG unless accepts_dense
// (always on the CPU; on Metal and CUDA for a medium with a convolution, their radial slab); one
// with a reduction is AK_E_SHAPE unless accepts_reduction.
ak_status build_tables(const ak_slab_medium& m, SlabTables& s, bool accepts_dense = false,
                       bool accepts_reduction = false);
// A slab of listed nodes: AK_E_SHAPE unless each of the CORNERS leading axes of `intensity`, of
// `pixels` pixels each, holds a node number in [0, n_nodes - 1] at every one. AK_OK on another
// slab.
ak_status check_listed(const SlabTables& s, const double* intensity, int64_t pixels);
// The node numbers (index) and weights of pixel w of a slab of listed nodes from its intensity
// axes of `pixels` pixels, after check_listed.
template <class Weight>
void read_listed(const double* intensity, int64_t pixels, int64_t w, int32_t* index,
                 Weight* weight) {
    for (int64_t j = 0; j < CORNERS; ++j) {
        index[j] = static_cast<int32_t>(intensity[j * pixels + w]);
        weight[j] = static_cast<Weight>(intensity[(CORNERS + j) * pixels + w]);
    }
}
// s.cells of the lookup's index: [Wx][Wy] the flat node i n_defect + k, or [Wx][Wy][4] listed.
void number_cells(SlabTables& s, const int32_t* index);
// Flat nodes i n_defect + k that the pixels of node_index interpolate (their corners; the listed
// ones; the base terms of nodes i and i + 1 with AK_DEFECT_WEIGHTS), ascending.
std::vector<int64_t> window_nodes(const SlabTables& s, const std::vector<int32_t>& node_index);
// The node inverses (1 - tau S_k)^-1 of the nodes of `window` (window_nodes), every class, and
// (1 - tau S0)^-1 (on `threads` pool threads): the pixel kernels read no other node (the others
// keep an earlier tau's inverse, or 0); the caller keeps prepared false until its prepare is
// complete.
void invert_window(SlabTables& s, double tau, const std::vector<int64_t>& window, int32_t threads);
// Where the window pixels lie on the nodes of a slab of four nodes a pixel (slab_pixel.h Corners).
struct WindowLookup {
    const int32_t* index; // [Wx][Wy] flat node i n_defect + k; listed: [Wx][Wy][4] the nodes
    const double* weight; // [Wx][Wy] t; listed: not read
    const double* defect; // [Wx][Wy] u; listed: [Wx][Wy][4] the weights
};
// One class's window pixels whose M is the inverse (1 - tau S)^-1 of their own interpolated S.
struct PixelInverses {
    std::vector<int32_t> slot;  // [Wx][Wy] the pixel's block, -1: M interpolates the node inverses
    std::vector<double> blocks; // [count][g][g] column-major, or more
    int64_t count = 0;
};
// The pixel inverses of class v, on `threads` pool threads: those of the cells (number_cells) at
// whose four nodes, weighted equally, the interpolated node inverses M have |(1 - tau S) M - 1|_F
// above POOR_INVERSE, where S varies too much between nodes for M to precondition (GMRES stagnated
// on such classes). After invert_window and number_cells on a slab of four nodes a pixel
// (four_nodes).
void invert_pixels(const SlabTables& s, int64_t v, double tau, const WindowLookup& window,
                   int32_t threads, PixelInverses& out);
// ak_slab_solve's argument checks: AK_E_ARG null pointer, restart outside [1, AK_SLAB_MAX_RESTART],
// max_restarts < 0 or n_readouts < 1; AK_E_ALIGN pointer off the ABI alignment.
ak_status check_problem(const ak_slab_problem* p, const double* initial, const double* deviation,
                        const double* chi, const ak_slab_report* report);
// The readout tables of p [n_readouts][n_nodes][V][g] on a slab of listed nodes, in passes of
// READOUTS_PER_PASS (slab_pixel.h): pass r0 starts at real 2 r0 n_nodes V g and is
// [n_nodes][V][g][n] complex, its n readouts side by side (add_chi_terms).
std::vector<double> side_by_side(const SlabTables& s, const ak_slab_problem& p, int32_t threads);
// ak_slab_apply's checks: AK_E_ARG null y or out, AK_E_ALIGN a pointer (or stage_ms) off the ABI
// alignment, AK_E_SHAPE velocity outside [0, V), AK_E_PLAN not prepared.
ak_status check_apply(const SlabTables& s, int32_t velocity, const double* y, const double* out,
                      const double* stage_ms);
// ak_slab_fine_chi's argument checks (runs on the host): AK_E_ARG null pointer, factor < 1 or
// n_readouts < 1, AK_E_ALIGN a double array off the ABI alignment, AK_E_SHAPE a slab of
// AK_DEFECT_WEIGHTS or of listed nodes, or a fine mask run outside [0, fy Wy] or reversed.
ak_status check_fine(const SlabTables& s, const ak_slab_fine* fine, const double* deviation,
                     const double* chi);

#endif // ALKALICHI_CPU_SLAB_TABLES_H
