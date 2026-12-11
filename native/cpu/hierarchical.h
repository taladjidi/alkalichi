#ifndef ALKALICHI_CPU_HIERARCHICAL_H
#define ALKALICHI_CPU_HIERARCHICAL_H

#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"

// G * as a HODLR matrix over the box pixels (ak_slab_medium convolution; the layout of
// alkalichi/hierarchical.py HierarchicalMatrix) and its product on pixel-major blocks of fields,
// in two steps: the sends right @ x of every off-diagonal block, then per output row the diagonal
// block's product plus left @ (its partner's send) of every level. Both run as pool tasks; each
// sum runs in a fixed order, so the product is the same at any thread count.

// Widest product kernel: a send or receive of more columns goes by pairs, reading the factors once
// per pair, so a wide field goes faster in blocks of this many columns.
constexpr int64_t MAX_PRODUCT_WIDTH = 12;

// One send task: rank rows [first, last) of block (level, half), half = 2 p + c in [0, 2^(l+1)).
struct SendTask {
    int64_t level, half, first, last;
};

struct Hierarchical {
    int64_t levels = 0, leaf = 0;
    int64_t rows = 0;           // box pixels the product reads and writes: the last mask pixel + 1
    std::vector<int64_t> ranks; // [levels] k_l
    std::vector<int64_t> left_at; // [levels] offset of left_l in factors
    std::vector<int64_t> right_at;
    std::vector<int64_t> sent_at; // [levels] offset of level l's sends, [2^(l+1)][k_l][width]
    std::vector<double> factors;  // diagonal, then left_l and right_l per level (backend.h)
    std::vector<SendTask> sends;  // the send step's tasks
};

// Copies m's convolution into h for a product over box pixels [0, rows): AK_E_SHAPE unless
// levels and ranks are within range and rows <= leaf 2^levels.
ak_status copy_hierarchical(const ak_slab_medium& m, int64_t rows, Hierarchical& h);
// Doubles of the sends' scratch at `width` doubles per pixel.
int64_t sent_size(const Hierarchical& h, int64_t width);
// Receive tasks: output rows in chunks of RECEIVE_ROWS.
int64_t receive_tasks(const Hierarchical& h);
// sent = right @ in for the rank rows of send task `task`, of the first `columns` of the `width`
// doubles per pixel (columns even, at most width).
void send(const Hierarchical& h, const double* in, int64_t width, int64_t columns, double* sent,
          int64_t task);
// out = (diagonal + sum_l left_l sent_l) for the output rows of receive task `task`.
void receive(const Hierarchical& h, const double* in, const double* sent, int64_t width,
             int64_t columns, double* out, int64_t task);

#endif // ALKALICHI_CPU_HIERARCHICAL_H
