// =============================================================================
// sobel.cu  -  Sobel edge detection (gradient magnitude) for 8-bit images
// =============================================================================
//         [-1 0 1]            [-1 -2 -1]
//   Gx =  [-2 0 2]  * I ,  Gy = [ 0  0  0] * I      (3x3 correlation)
//         [-1 0 1]            [ 1  2  1]
//
//   |G|  = sqrt(Gx^2 + Gy^2)
//   out  = round( 255 * |G| / max|G| )        (normalised to the full 8-bit range)
//
// Two kernels, launched back to back with NO host round-trip:
//
//   sobel_magnitude   2-D grid, one thread per pixel.
//       Computes Gx, Gy in exact integer arithmetic and stores the squared
//       magnitude m2 = Gx^2 + Gy^2 (<= 2 * 1020^2, fits in 32 bits).
//       It ALSO computes the image-wide maximum of m2 with a two-level
//       PARALLEL REDUCTION: warp-shuffle max inside each warp, shared memory
//       across the warps of a block, then ONE atomicMax per block in global
//       memory. The integer max is order-independent -> deterministic.
//
//   sobel_normalize   1-D grid, one thread per pixel. Reads max(m2) directly
//       from device memory and writes the 8-bit edge map.
//
// Boundary handling: clamp-to-edge (replicate), same as the Gaussian filter.
// =============================================================================

__device__ __forceinline__ int clamp_idx(int v, int lo, int hi)
{
    return min(max(v, lo), hi);
}

// -----------------------------------------------------------------------------
// Launch: grid = (ceil(W/bx), ceil(H/by)), block = (bx, by) with bx*by a
// multiple of 32 and <= 1024. *max_m2 must be zeroed by the host beforehand.
// -----------------------------------------------------------------------------
extern "C" __global__
void sobel_magnitude(const unsigned char* __restrict__ in,
                     unsigned int* __restrict__ m2_out,
                     unsigned int* __restrict__ max_m2,
                     int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool inside = (x < width) && (y < height);

    unsigned int m2 = 0u;
    if (inside) {
        // Clamped neighbour rows / columns.
        const int xm = clamp_idx(x - 1, 0, width - 1);
        const int xp = clamp_idx(x + 1, 0, width - 1);
        const int ym = clamp_idx(y - 1, 0, height - 1);
        const int yp = clamp_idx(y + 1, 0, height - 1);
        const unsigned char* r0 = in + (size_t)ym * width;   // row above
        const unsigned char* r1 = in + (size_t)y  * width;   // current row
        const unsigned char* r2 = in + (size_t)yp * width;   // row below

        const int p00 = r0[xm], p01 = r0[x], p02 = r0[xp];
        const int p10 = r1[xm],              p12 = r1[xp];
        const int p20 = r2[xm], p21 = r2[x], p22 = r2[xp];

        const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
        const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
        m2 = (unsigned int)(gx * gx + gy * gy);
        m2_out[(size_t)y * width + x] = m2;
    }
    // NOTE: no early return above - every thread must take part in the
    // reduction below (shuffles and __syncthreads need the whole block).

    // ---- Level 1: warp-level max with register shuffles (no shared memory).
    unsigned int v = m2;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = max(v, __shfl_down_sync(0xffffffffu, v, offset));
    }

    // ---- Level 2: one value per warp -> shared memory -> warp 0 reduces.
    __shared__ unsigned int s_warp_max[32];          // up to 1024 threads
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x * blockDim.y + 31) >> 5;
    if (lane == 0) s_warp_max[warp] = v;
    __syncthreads();

    if (warp == 0) {
        v = (lane < nwarps) ? s_warp_max[lane] : 0u;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = max(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        // ---- Level 3: one global atomic per block.
        if (lane == 0) atomicMax(max_m2, v);
    }
}

// -----------------------------------------------------------------------------
// Launch: grid = ceil(n / blockDim.x), block = blockDim.x (e.g. 256).
// -----------------------------------------------------------------------------
extern "C" __global__
void sobel_normalize(const unsigned int* __restrict__ m2,
                     const unsigned int* __restrict__ max_m2,
                     unsigned char* __restrict__ out,
                     int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const unsigned int mx = *max_m2;      // same address for all -> broadcast
    if (mx == 0u) {                        // flat image: no edges anywhere
        out[i] = 0;
        return;
    }
    // IEEE single precision (sqrtf and '/' are correctly rounded by default),
    // evaluated in the same order as the CPU reference -> identical results.
    const float scaled = (255.0f * sqrtf((float)m2[i])) / sqrtf((float)mx);
    out[i] = (unsigned char)(scaled + 0.5f);
}
