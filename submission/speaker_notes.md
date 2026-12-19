# TEAM 12 – Speaker notes (10-minute presentation)

Generated from `Team12_CUDA_MRI_Enhancement_Presentation.pptx`; numbers come from `benchmarks/results/colab_t4`.

Total: 1270 words, about 9.1 minutes at 140 words per minute.

## Slide 1: TEAM 12 – CUDA-Accelerated MRI Image Enhancement Pipeline

*~28 s*

Good morning. We are Team 12. Our project accelerates a brain-MRI enhancement pipeline with CUDA: histogram equalization for contrast, a 5x5 Gaussian filter for denoising and Sobel edge detection. We wrote each algorithm twice, once as a sequential CPU program and once as our own CUDA kernels, checked that both give identical images, and measured where the speed-up comes from and where it is lost.

## Slide 2: What we will show

*~18 s*

Here is the plan. It follows the points of the project statement: the idea and the data, the sequential and the CUDA methods with the kernel configuration, the algorithms, the experiments and results, the analysis of speed-up and bottlenecks, and the conclusion.

## Slide 3: Why accelerate MRI enhancement?

*~30 s*

MRI slices have low global contrast, noise, and their boundaries carry the clinical information. Every operation we apply touches each pixel with a small fixed amount of work, and it is repeated for every slice of every study. That is the classic data-parallel workload a GPU is built for. Our objectives were to build a correct sequential reference, our own CUDA kernels, optimize them, and explain the measured results.

## Slide 4: Data: IXI brain MRI dataset (T2-weighted)

*~30 s*

We use the public IXI dataset, real T2-weighted scans of healthy subjects. Instead of downloading the 3.6 gigabyte archive we stream it and keep only the first three volumes. From each volume we take an axial slice and map it to 8 bits with a documented percentile rule. For the scalability experiments we resample the same slice up to 4096 squared; that changes the workload, not the medical content.

## Slide 5: Integrated enhancement pipeline

*~27 s*

This is the pipeline. The 8-bit slice is uploaded to the GPU once. Histogram equalization stretches the contrast, the Gaussian removes noise and Sobel extracts the edges. All intermediates stay in device memory and only the final image comes back. Because each stage maps 8 bits to 8 bits, we can change the order and we do measure the alternative order later.

## Slide 6: Algorithms

*~38 s*

Histogram equalization builds the histogram, its cumulative sum and a lookup table that spreads the gray levels. The Gaussian is the 5 by 5 binomial kernel, a sigma of one pixel, with integer weights that sum to 256, and it is separable into a row and a column pass. Sobel computes horizontal and vertical gradients and their magnitude, normalized by the global maximum. We chose integer weights on purpose: the CPU and the GPU then compute exactly the same numbers, so correctness can be tested with exact equality.

## Slide 7: Sequential CPU implementation

*~34 s*

The sequential version visits one pixel at a time with explicit loops, exactly as in C. We compile these loops with Numba in single-threaded mode, so the baseline is real machine code and the comparison is fair. The table shows the measured CPU times. Note that the separable Gaussian is about three times faster on the CPU, because a single core is limited by the amount of arithmetic. Keep that in mind: on the GPU the same trick behaves differently.

## Slide 8: CUDA implementation: one thread per pixel

*~33 s*

In CUDA the image becomes a grid of blocks, and each block is a small tile of threads, one thread per output pixel. The thread computes its pixel coordinates from its block and thread indices, and the threads that fall outside the image simply return. We wrote ten kernels covering five parallel patterns: atomic scatter for the histogram, a parallel prefix sum for the CDF, maps, stencils for the filters, and a reduction for the Sobel maximum.

## Slide 9: Kernel configuration and memory model

*~35 s*

This table is the exact launch configuration for a 2048 by 2048 image, with the register and shared-memory usage reported by the compiler. 2-D kernels use 16 by 16 blocks, so a 128 by 128 grid. The scan uses a single block of 256 threads, one per histogram bin. On the right is the memory model: global memory for the images, shared memory for tiles, private histograms and scan buffers, constant memory for the broadcast filter weights, and registers for accumulators.

## Slide 10: Optimization techniques

*~33 s*

These are the optimizations we measured. One, privatize the histogram in shared memory, so the many updates to the same bin happen on chip. Two, tile the Gaussian input into shared memory with a two-pixel halo so every byte is loaded once per block. Three, the separable filter, which cuts the work from 25 to 10 per pixel. Four, block-size tuning and occupancy. And five, keeping the whole pipeline on the device and using pinned host memory.

## Slide 11: Experimental setup and correctness

*~31 s*

Here is the setup. Kernel time is measured with CUDA events by the GPU itself; end-to-end time adds the two PCIe copies. We warm up the GPU, repeat each measurement and report medians. On correctness: the automated test suite covers edge cases such as a one-pixel image, non-square images and sizes that are not multiples of the block, and every GPU output is bit-identical to the CPU output. The maximum error is zero.

## Slide 12: Visual results on a real MRI slice

*~32 s*

These are real outputs from the GPU: the original slice and its histogram, the equalized image and its flattened histogram, the Gaussian-denoised image, the Sobel edge map, and the final pipeline output. Equalization makes the anatomy much more visible but also amplifies the noise in the black background. We measured the stage order: denoising before equalization does not remove this effect, because the equalization re-stretches the residual noise. So no order is universally best.

## Slide 13: Results: CPU vs GPU execution time

*~33 s*

This is the main result, on a log scale. The CPU time grows linearly with the image. The GPU kernel time is almost flat for small images, because there is not enough work to fill the GPU, and then grows linearly too. At 4096 squared the whole pipeline takes 387 milliseconds on one CPU core and 3.19 milliseconds of GPU kernel time. The orange line includes the PCIe transfers, and that gap is the next point.

## Slide 14: Speed-up, scalability and where the GPU time goes

*~32 s*

On the left, the speed-up. Counting only kernels, it grows from 14 times at 256 squared to about 132 times once the GPU is saturated. Including the transfers, it is 9 to 37 times. The right chart shows why: for large images the two PCIe copies, in amber, take about 69 percent of the GPU time. Moving the image costs more than processing it, which is why we keep the whole pipeline on the device.

## Slide 15: Optimization results: what helped most

*~50 s*

Three findings. Left: for the Gaussian, the separable version is fastest for large images, and the shared-memory tiled version is 9 percent faster than the plain global-memory version, a modest gain because the hardware cache already captures part of that reuse. The global kernel uses only about 9 percent of the DRAM bandwidth, so it is limited by the number of load instructions, which is exactly what the separable version reduces. Middle: privatizing the histogram removes atomic contention and is about 15 times faster on the MRI slice. Right: the fastest block shapes were 32x8 and the slowest 32x32, 8x8; all configurations reach full theoretical occupancy on this GPU, so the differences come from memory access patterns.

## Slide 16: Bottlenecks and technical discussion

*~36 s*

To summarise the bottlenecks, in order. First, PCIe transfers dominate end-to-end time for large images; pinned memory helps, and CUDA streams could overlap copies with computation. Second, the stencil kernels are limited by memory instructions rather than arithmetic, which is why cutting the number of loads (the separable filter) helped most. Third, atomic contention in the histogram, which privatization fixed. Fourth, small images do not have enough parallel work, so launch overhead dominates. In every size we tested, the GPU was still faster end-to-end.

## Slide 17: Conclusion

*~26 s*

To conclude: we built the full pipeline twice and the outputs match exactly. The GPU gives large speed-ups once the image is big enough, and the remaining cost is mainly data movement. Not every textbook optimization pays off on a modern GPU, so measuring was essential. Medically, equalization improves visibility but amplifies noise. Thank you, we are happy to take questions.
