// =============================================================================
// gaussian.cu  -  5x5 Gaussian denoising, three CUDA implementations (Team 12)
// =============================================================================
// Kernel: normalised 5x5 binomial Gaussian (sigma = 1.0 px)
//
//        [1 4 6 4 1]^T [1 4 6 4 1]          integer weights, sum = 256
//   G =  ------------------------
//                  256
//
//   out(x,y) = ( sum_{i,j=-2..2} G[i][j] * in(clamp(x+j), clamp(y+i)) + 128 ) >> 8
//
// Integer arithmetic makes all three GPU variants and the CPU reference produce
// IDENTICAL output (verified by the test-suite).
//
// Boundary handling: CLAMP-TO-EDGE (replicate). A neighbour coordinate outside
// the image is clamped to the nearest valid row/column.
//
// Thread mapping (all variants): 2-D grid of 2-D blocks, one thread per output
// pixel:   x (column) = blockIdx.x * blockDim.x + threadIdx.x
//          y (row)    = blockIdx.y * blockDim.y + threadIdx.y
//          grid       = ( ceil(W / blockDim.x), ceil(H / blockDim.y) )
// Row-major storage: pixel (x,y) is at in[y * W + x]. Threads with consecutive
// threadIdx.x touch consecutive addresses -> coalesced global accesses.
//
//   Variant                 global reads / px   arithmetic / px   extra memory
//   gaussian5x5_global      25 (cache-served)   25 MAC            -
//   gaussian5x5_shared      ~(B+4)^2/B^2        25 MAC            tile in smem
//   gaussian_row/col_pass   5 + 5               10 MAC            W*H*2 B temp
// =============================================================================

#define RADIUS 2
#define KSIZE  5

// Filter weights live in CONSTANT memory: every thread of a warp reads the
// same weight at the same time, which the constant cache broadcasts.
__constant__ int c_gauss2d[KSIZE][KSIZE] = {
    { 1,  4,  6,  4, 1},
    { 4, 16, 24, 16, 4},
    { 6, 24, 36, 24, 6},
    { 4, 16, 24, 16, 4},
    { 1,  4,  6,  4, 1}
};
__constant__ int c_gauss1d[KSIZE] = {1, 4, 6, 4, 1};

__device__ __forceinline__ int clamp_int(int v, int lo, int hi)
{
    return min(max(v, lo), hi);
}

// -----------------------------------------------------------------------------
// Variant A - direct 5x5 convolution reading GLOBAL memory (baseline).
// Each thread fetches its own 25 neighbours; neighbouring threads fetch
// overlapping pixels, so most reads are served by the L1/L2 caches.
// -----------------------------------------------------------------------------
extern "C" __global__
void gaussian5x5_global(const unsigned char* __restrict__ in,
                        unsigned char* __restrict__ out,
                        int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
    const int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (x >= width || y >= height) return;   // threads outside the image idle

    int acc = 0;
    #pragma unroll
    for (int i = -RADIUS; i <= RADIUS; ++i) {
        const int yy = clamp_int(y + i, 0, height - 1);
        const unsigned char* row = in + (size_t)yy * width;
        #pragma unroll
        for (int j = -RADIUS; j <= RADIUS; ++j) {
            const int xx = clamp_int(x + j, 0, width - 1);
            acc += c_gauss2d[i + RADIUS][j + RADIUS] * (int)row[xx];
        }
    }
    out[(size_t)y * width + x] = (unsigned char)((acc + 128) >> 8);
}

// -----------------------------------------------------------------------------
// Variant B - tiled convolution with SHARED memory.
//
// Shared-memory layout (dynamic, row-major), for a block of BX x BY threads:
//
//        <------------- BX + 4 ------------->
//      +----+----------------------------+----+   ^
//      |halo|          top halo (2 rows) |halo|   |
//      +----+----------------------------+----+   |
//      | 2  |                            | 2  |   |
//      |cols|   BX x BY  output pixels   |cols| BY + 4
//      |    |   (one per thread)         |    |   |
//      +----+----------------------------+----+   |
//      |halo|        bottom halo (2 rows)|halo|   |
//      +----+----------------------------+----+   v
//
//   tile size = (BX+4)*(BY+4) bytes; e.g. 16x16 block -> 20*20 = 400 B.
//
// Phase 1: all BX*BY threads cooperatively copy the tile (including halo) from
//          global memory. The tile is linearised and walked with a block-
//          strided loop, so consecutive threads load consecutive bytes of a
//          tile row (coalesced) and the halo is covered for any block shape.
//          Out-of-image coordinates are clamped -> identical boundary rule.
// Barrier: __syncthreads() - nobody reads the tile until it is complete.
// Phase 2: each thread computes its pixel from 25 shared-memory reads.
//          Every input byte is read from global memory ~once per block and
//          re-used by up to 25 threads from on-chip memory.
// -----------------------------------------------------------------------------
extern "C" __global__
void gaussian5x5_shared(const unsigned char* __restrict__ in,
                        unsigned char* __restrict__ out,
                        int width, int height)
{
    extern __shared__ unsigned char s_tile[];       // size set at launch

    const int tile_w = blockDim.x + 2 * RADIUS;
    const int tile_h = blockDim.y + 2 * RADIUS;
    const int tile_n = tile_w * tile_h;

    // Global coordinates of the tile's top-left corner (including halo).
    const int x0 = blockIdx.x * blockDim.x - RADIUS;
    const int y0 = blockIdx.y * blockDim.y - RADIUS;

    // Linear thread id inside the block, and number of threads in the block.
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    // ---- Phase 1: cooperative, coalesced tile load (with clamped halo).
    for (int idx = tid; idx < tile_n; idx += nthreads) {
        const int ty = idx / tile_w;
        const int tx = idx - ty * tile_w;
        const int gx = clamp_int(x0 + tx, 0, width - 1);
        const int gy = clamp_int(y0 + ty, 0, height - 1);
        s_tile[idx] = in[(size_t)gy * width + gx];
    }
    __syncthreads();   // tile complete -> safe to read neighbours' pixels

    // ---- Phase 2: compute (bounds check AFTER the barrier).
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int acc = 0;
    #pragma unroll
    for (int i = 0; i < KSIZE; ++i) {
        const unsigned char* trow = s_tile + (threadIdx.y + i) * tile_w + threadIdx.x;
        #pragma unroll
        for (int j = 0; j < KSIZE; ++j) {
            acc += c_gauss2d[i][j] * (int)trow[j];
        }
    }
    out[(size_t)y * width + x] = (unsigned char)((acc + 128) >> 8);
}

// -----------------------------------------------------------------------------
// Variant C - SEPARABLE convolution: G = g^T g, so the 2-D filter equals a
// horizontal 1-D pass followed by a vertical 1-D pass. Work drops from
// 25 to 5 + 5 = 10 multiply-adds per pixel, at the cost of a second kernel
// launch and an intermediate image.
//
// The intermediate keeps the UN-normalised row sums (max 255*16 = 4080), which
// fit in 16 bits; normalisation by 256 happens once, after the vertical pass,
// so the result is bit-identical to the direct 5x5 filter.
// -----------------------------------------------------------------------------
extern "C" __global__
void gaussian_row_pass(const unsigned char* __restrict__ in,
                       unsigned short* __restrict__ tmp,
                       int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const unsigned char* row = in + (size_t)y * width;
    int acc = 0;
    #pragma unroll
    for (int j = -RADIUS; j <= RADIUS; ++j) {
        acc += c_gauss1d[j + RADIUS] * (int)row[clamp_int(x + j, 0, width - 1)];
    }
    tmp[(size_t)y * width + x] = (unsigned short)acc;       // <= 4080
}

extern "C" __global__
void gaussian_col_pass(const unsigned short* __restrict__ tmp,
                       unsigned char* __restrict__ out,
                       int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int acc = 0;
    #pragma unroll
    for (int i = -RADIUS; i <= RADIUS; ++i) {
        // A warp reads 32 consecutive elements of the same row -> coalesced,
        // even though the filter runs vertically.
        const int yy = clamp_int(y + i, 0, height - 1);
        acc += c_gauss1d[i + RADIUS] * (int)tmp[(size_t)yy * width + x];
    }
    out[(size_t)y * width + x] = (unsigned char)((acc + 128) >> 8);
}
