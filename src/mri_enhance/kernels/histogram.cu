// =============================================================================
// histogram.cu  -  256-bin intensity histogram of an 8-bit image (Team 12)
// =============================================================================
// The image is treated as a flat 1-D array of n = width*height bytes, so these
// kernels use a 1-D grid of 1-D blocks.
//
// Two variants are provided so their performance can be compared:
//
//   1. histogram_global_atomic     (baseline)
//        one thread per pixel, one atomicAdd on a GLOBAL-memory bin per pixel.
//        All threads that see the same intensity serialise on the same address.
//        Brain MRI has a large black background (intensity 0), so bin 0 is a
//        severe contention hot-spot.
//
//   2. histogram_shared_privatized (optimised)
//        each block builds a PRIVATE 256-bin histogram in SHARED memory
//        (fast on-chip atomics, contention limited to one block), using a
//        grid-stride loop so every thread processes several pixels (thread
//        coarsening). At the end each block merges its private copy into the
//        global histogram with at most 256 global atomics.
//
// Both kernels require `hist` to be zeroed by the host before launch.
// =============================================================================

#define NUM_BINS 256

// -----------------------------------------------------------------------------
// Variant 1: global-memory atomics (baseline)
//   grid  = ceil(n / blockDim.x) blocks          (1-D)
//   block = blockDim.x threads (e.g. 256)         (1-D)
//   thread i handles pixel i.
// -----------------------------------------------------------------------------
extern "C" __global__
void histogram_global_atomic(const unsigned char* __restrict__ img,
                             unsigned int* __restrict__ hist,
                             int n)
{
    // Global linear index of this thread = its pixel index.
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Threads in the last block may lie past the end of the image.
    if (i < n) {
        // Read-modify-write on global memory; atomicAdd makes concurrent
        // increments of the same bin from different threads safe.
        atomicAdd(&hist[img[i]], 1u);
    }
}

// -----------------------------------------------------------------------------
// Variant 2: shared-memory privatised histogram (optimised)
//   grid  = min(ceil(n / blockDim.x), blocks_cap) (1-D, capped by the host)
//   block = blockDim.x threads (e.g. 256)
//   shared memory = 256 * 4 B = 1 KiB per block (static)
// -----------------------------------------------------------------------------
extern "C" __global__
void histogram_shared_privatized(const unsigned char* __restrict__ img,
                                 unsigned int* __restrict__ hist,
                                 int n)
{
    // Private per-block histogram, visible to all threads of this block only.
    __shared__ unsigned int s_hist[NUM_BINS];

    // (1) Cooperatively zero the private histogram. A strided loop works for
    //     any blockDim.x (smaller or larger than 256).
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    // Barrier: no thread may start counting before all bins are zeroed.
    __syncthreads();

    // (2) Grid-stride loop: thread t of the whole grid processes pixels
    //     t, t + S, t + 2S, ... with S = total number of threads in the grid.
    //     Consecutive threads read consecutive bytes -> coalesced loads.
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        atomicAdd(&s_hist[img[i]], 1u);   // shared-memory atomic (on-chip)
    }
    // Barrier: the private histogram must be complete before it is merged.
    __syncthreads();

    // (3) Merge: one global atomic per non-empty bin per block.
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        unsigned int c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&hist[b], c);
        }
    }
}
