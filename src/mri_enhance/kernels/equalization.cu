// =============================================================================
// equalization.cu  -  histogram equalisation: CDF scan, LUT, LUT application
// =============================================================================
// Histogram equalisation maps every grey level v through
//
//            lut[v] = round( (cdf[v] - cdf_min) * 255 / (N - cdf_min) )
//
// where cdf is the cumulative histogram, N the pixel count and cdf_min the
// CDF value of the darkest intensity that actually occurs in the image.
//
// Kernel 1  equalization_build_lut   ONE block of exactly 256 threads
//      * thread t owns histogram bin t
//      * inclusive PARALLEL PREFIX SUM (Hillis-Steele scan) in shared memory,
//        log2(256) = 8 steps, double-buffered to avoid read/write races
//      * finds cdf_min in parallel, then computes lut[t] with exact 64-bit
//        integer arithmetic (so the GPU matches the CPU bit-for-bit)
//
// Kernel 2  apply_lut                 1-D grid, one thread per pixel
//      * the 256-byte LUT is staged into SHARED memory once per block,
//        then every pixel does out[i] = lut[in[i]] from on-chip memory.
//        (Constant memory would serialise here because neighbouring threads
//        look up DIFFERENT addresses; shared memory serves them in parallel.)
// =============================================================================

#define NUM_BINS 256

// -----------------------------------------------------------------------------
// Kernel 1: scan + LUT.  Launch: grid = (1), block = (256).
// -----------------------------------------------------------------------------
extern "C" __global__
void equalization_build_lut(const unsigned int* __restrict__ hist,
                            unsigned int* __restrict__ cdf_out,
                            unsigned char* __restrict__ lut,
                            int n_pixels)
{
    // Two ping-pong buffers: in every scan step threads READ from one buffer
    // and WRITE to the other, so no thread overwrites a value that another
    // thread still needs to read in the same step.
    __shared__ unsigned int s_buf[2][NUM_BINS];
    __shared__ unsigned int s_cdf_min;

    const int t = threadIdx.x;          // bin index 0..255
    const unsigned int h = hist[t];     // coalesced load of the histogram

    s_buf[0][t] = h;
    __syncthreads();

    // ---- Hillis-Steele inclusive scan: after step k, s_buf holds sums of
    //      the previous 2^(k+1) bins. 8 steps for 256 bins.
    int src = 0;
    for (int offset = 1; offset < NUM_BINS; offset <<= 1) {
        unsigned int v = s_buf[src][t];
        if (t >= offset) {
            v += s_buf[src][t - offset];
        }
        s_buf[1 - src][t] = v;
        __syncthreads();                // whole step finished before next one
        src = 1 - src;
    }
    const unsigned int cdf = s_buf[src][t];
    cdf_out[t] = cdf;                   // exported for validation / plotting

    // ---- cdf_min: the CDF is non-decreasing, so the first non-zero CDF entry
    //      belongs to the darkest intensity present. Exactly one thread has
    //      h > 0 and cdf[t-1] == 0, so this shared write is race-free.
    const unsigned int prev = (t == 0) ? 0u : s_buf[src][t - 1];
    if (h > 0u && prev == 0u) {
        s_cdf_min = cdf;
    }
    __syncthreads();                    // make s_cdf_min visible to all

    const unsigned int cdf_min = s_cdf_min;
    const unsigned int denom = (unsigned int)n_pixels - cdf_min;

    unsigned char value;
    if (denom == 0u) {
        // Constant-intensity image: there is no contrast to stretch, so we
        // use the identity mapping (output == input).
        value = (unsigned char)t;
    } else {
        // Bins darker than the minimum present intensity have cdf < cdf_min
        // (they never occur in the image); clamp them to 0.
        const unsigned long long num =
            (unsigned long long)(cdf > cdf_min ? cdf - cdf_min : 0u) * 255ull;
        // Integer round-half-up: (num + denom/2) / denom.
        value = (unsigned char)((num + denom / 2u) / denom);
    }
    lut[t] = value;
}

// -----------------------------------------------------------------------------
// Kernel 2: out[i] = lut[in[i]].
//   grid  = ceil(n / blockDim.x), block = blockDim.x (e.g. 256)
//   shared memory = 256 B per block (static)
// -----------------------------------------------------------------------------
extern "C" __global__
void apply_lut(const unsigned char* __restrict__ in,
               unsigned char* __restrict__ out,
               const unsigned char* __restrict__ lut,
               int n)
{
    __shared__ unsigned char s_lut[NUM_BINS];

    // Cooperative load of the LUT into shared memory.
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        s_lut[b] = lut[b];
    }
    // Barrier BEFORE the bounds check: every thread of the block must reach
    // __syncthreads(), otherwise the behaviour is undefined.
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = s_lut[in[i]];          // coalesced read and write
    }
}
