# Benchmark results - NVIDIA GeForce RTX 4060

Generated 2026-12-10 01:20:20 by `benchmarks/run_benchmarks.py` (all values measured).

## Environment

| property | value |
|---|---|
| backend | CuPy RawModule + NVRTC (driver API only) |
| gpu_name | NVIDIA GeForce RTX 4060 |
| compute_capability | 8.9 |
| total_memory_gb | 8.0 |
| multiprocessors | 24 |
| warp_size | 32 |
| max_threads_per_block | 1024 |
| max_threads_per_sm | 1536 |
| max_shared_mem_per_block_kb | 48.0 |
| max_shared_mem_per_sm_kb | 100.0 |
| registers_per_sm | 65536 |
| max_blocks_per_sm | 24 |
| clock_mhz | 2505.0 |
| memory_clock_mhz | 8501.0 |
| memory_bus_width_bits | 128 |
| l2_cache_kb | 24576.0 |
| driver_cuda_version | 13.5 |
| toolkit_cuda_version | 12.9 (CuPy runtime) |
| compiler | NVRTC 12.9 |
| peak_bandwidth_gbs | 272.0 |
| cpu_name | 12th Gen Intel(R) Core(TM) i5-12400F |
| cpu_logical_cores | 12 |
| os | Windows 10 |
| python | 3.11.5 |


CPU reference: Numba @njit, single thread, no fastmath. Repeats: CPU 7, GPU 50 (+3 warm-up). Statistic: median.


## Key findings (generated from the tables below)

* Correctness: all timed GPU outputs matched the CPU reference exactly (True).
* Pipeline speed-up (kernels only) grows from 7.8x at 256x256 to 113.1x (max) / 98.6x at 4096x4096.
* End-to-end speed-up including PCIe transfers: 5.0x at 256x256 and 30.7x at 4096x4096; the GPU was faster than the sequential CPU end-to-end at every size tested.
* Transfers (H2D + D2H) take 67% of the GPU end-to-end time at 4096x4096 (vs 35% at 256x256): once the image is large, moving it over PCIe costs more than processing it.
* From 256x256 to 512x512 the pixel count grows 4x but GPU kernel time changes only 0.74x (0.083 -> 0.061 ms): small images cannot fill the GPU, so a large part of the time is fixed launch overhead (6 kernel launches + 2 memsets per pipeline run).
* CPU time scales ~linearly with pixels (256x pixels -> 288x time).
* Gaussian @ 256x256: fastest = shared (0.0124 ms); shared-memory tiles are about as fast as the global-memory baseline (0.0124 vs 0.0124 ms); separable = 0.0173 ms.
* Gaussian @ 512x512: fastest = global (0.0172 ms); shared-memory tiles are 12% slower than the global-memory baseline (0.0193 vs 0.0172 ms); separable = 0.0266 ms.
* Gaussian @ 1024x1024: fastest = separable (0.0392 ms); shared-memory tiles are 4% slower than the global-memory baseline (0.0478 vs 0.0458 ms); separable = 0.0392 ms.
* Gaussian @ 2048x2048: fastest = separable (0.1155 ms); shared-memory tiles are 6% slower than the global-memory baseline (0.1656 vs 0.1556 ms); separable = 0.1155 ms.
* Gaussian @ 4096x4096: fastest = separable (0.5775 ms); shared-memory tiles are 7% slower than the global-memory baseline (0.6757 vs 0.6292 ms); separable = 0.5775 ms.
* Effective DRAM bandwidth at 4096x4096 (minimum bytes / time): Gaussian global 53 GB/s, separable 174 GB/s, peak ~272 GB/s; L2 cache = 24 MB.
* On the CPU the separable Gaussian is 3.2x faster than the direct 5x5 (10 vs 25 multiply-adds per pixel): the algorithmic saving is visible on a sequential processor.
* Block sweep, gaussian global: best 16x16 (0.1587 ms), worst 8x8 (0.2393 ms, theoretical occupancy 1.00).
* Block sweep, gaussian shared: best 16x16 (0.1675 ms), worst 32x32 (0.2556 ms, theoretical occupancy 0.67).
* Block sweep, gaussian separable: best 32x8 (0.1167 ms), worst 32x32 (0.1733 ms, theoretical occupancy 0.67).
* Block sweep, sobel: best 16x16 (0.1710 ms), worst 32x32 (0.2600 ms, theoretical occupancy 0.67).
* Histogram on the MRI slice: shared-memory privatization is 51x faster than global atomics (1.255 vs 0.025 ms).
* Global-atomic histogram time by image: MRI slice 1.255 ms, uniform random 0.513 ms, constant image 1.999 ms - more pixels hitting the same bin = more serialised atomics.
* PCIe at 4096x4096: pinned host memory reaches 12.8 GB/s H2D vs 10.2 GB/s pageable.


## Discussion (generated)

**Speed-up and scalability.** The sequential CPU time grows linearly with the number of pixels (0.64 ms at 256² → 185.4 ms at 4096²). The GPU kernel time grows much more slowly than the pixel count for the smallest images (0.083 ms at 256², 0.061 ms at 512², for 4× more pixels). A 256² image provides 65,536 threads, only 1.8× the 36,864 threads this GPU keeps resident, so each kernel finishes in microseconds, comparable to its launch cost. The 6 kernel launches and 2 memsets of the pipeline then dominate. Once the GPU is saturated (≥ 1024²) the kernel speed-up settles at 90–113× and the GPU time also grows linearly with the image size.

**Kernel time vs end-to-end time.** Including PCIe copies, the speed-up is 5.0–34.9× instead of 7.8–113.1×. For images ≥ 1024², H2D + D2H take 67–72 % of the GPU end-to-end time. Moving a byte over PCIe (~10–13 GB/s) costs more than the few operations performed on it. This is why the pipeline keeps every intermediate on the device (2 transfers instead of 6 for three separate stage calls). Page-locked (pinned) host memory raises H2D bandwidth from 10.2 to 12.8 GB/s at 4096². Overlapping the copy of slice k+1 with the computation of slice k (CUDA streams) would hide most of the remaining transfer time for a whole volume.

**Histogram: atomic contention.** With global atomics, all pixels sharing an intensity serialise on one address. The black background alone is 39 % of the MRI slice. The global-atomic kernel was slowest on the *constant image* input (1.999 ms) and fastest on the *uniform random* input (0.513 ms). Privatising the histogram in shared memory (fast on-chip atomics, then ≤ 256 global atomics per block) made it **51× faster on the MRI slice** and almost insensitive to the intensity distribution (0.0244–0.0307 ms).

**Gaussian: tiling vs separability.** The tiled shared-memory kernel was **not faster** than the global-memory baseline: it was slower at 4 of 5 sizes and within ±2 % at 1 (+6 % at 2048²). This GPU caches global loads in L1 and a 24 MB L2, so the 25 overlapping reads of neighbouring threads already hit in cache: the reuse that tiling provides is mostly already done by hardware. The tiled kernel still issues 25 loads per pixel (from shared memory instead of L1) and adds a cooperative load loop, 56 % extra halo loads for a 16×16 block, and a __syncthreads() barrier. The global kernel moves only 53 GB/s of the ~272 GB/s peak at 4096², so it is limited by the number of memory instructions rather than DRAM bandwidth. The **separable** version cuts those from 25 to 10 per pixel and was the fastest variant at 1024², 2048², 4096² (0.116 vs 0.156 ms global at 2048²). Its cost is a 32 MB uint16 intermediate. At 4096² that exceeds the 24 MB L2 and the kernel reaches 174 GB/s (64 % of peak), i.e. it becomes DRAM-bound. For images ≤ 512² all three variants take 0.01–0.02 ms: they are launch-bound, and the ranking there is within run-to-run noise. On the sequential CPU, the same separable algorithm is 3.2× faster, because a single core is compute-bound. *The same optimisation has a very different value on different architectures.*

**Block configuration.** gaussian global: best 16x16 (0.159 ms), worst 8x8 (0.239 ms); gaussian shared: best 16x16 (0.168 ms), worst 32x32 (0.256 ms); gaussian separable: best 32x8 (0.117 ms), worst 32x32 (0.173 ms); sobel: best 16x16 (0.171 ms), worst 32x32 (0.260 ms). Blocks of 256 threads (16×16 or 32×8) were best or within a few percent of the best. With 8×8 blocks a warp covers 4 rows of 8 pixels, so each warp-wide load touches 4 separate row segments (less coalescing) and the scheduler juggles many tiny blocks. With 32×32 = 1024 threads only one block fits on an SM (1536 threads/SM), so theoretical occupancy falls to 0.67 and a whole SM idles at each block's __syncthreads()/tail. Every configuration produced bit-identical output.

**Bottlenecks (large images, most important first):** (1) PCIe transfers (~69 % of end-to-end GPU time); (2) memory instructions and traffic in the stencil kernels: the heaviest stage at 4096² was **sobel** (0.825 ms of 1.880 ms of kernels); Sobel writes and re-reads a 4-byte |G|² per pixel; (3) atomic contention in the histogram, removed by privatisation; (4) launch overhead and under-utilisation for images ≤ 512².


## Correctness

51 of 51 CPU/GPU comparisons are exact (max abs error over all: 0).


## Complete pipeline

| size | cpu_ms | gpu_h2d_ms | gpu_kernels_ms | gpu_d2h_ms | gpu_gpu_total_ms | speedup_kernels | speedup_end_to_end | transfer_fraction | matches_cpu |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.643 | 0.0176 | 0.0826 | 0.0275 | 0.1279 | 7.8 | 5.0 | 0.35 | True |
| 512 | 2.855 | 0.0402 | 0.0609 | 0.0718 | 0.1815 | 46.9 | 15.7 | 0.62 | True |
| 1024 | 11.479 | 0.1389 | 0.1273 | 0.1935 | 0.4639 | 90.2 | 24.7 | 0.72 | True |
| 2048 | 46.820 | 0.3957 | 0.4138 | 0.5283 | 1.3421 | 113.1 | 34.9 | 0.69 | True |
| 4096 | 185.434 | 1.9478 | 1.8798 | 2.0763 | 6.0327 | 98.6 | 30.7 | 0.67 | True |


## Per-operation times

| size | operation | implementation | median_ms | std_ms | throughput_mpix_s | matches_cpu |
|---|---|---|---|---|---|---|
| 256 | histogram | CPU sequential | 0.0488 | 0.0013 | 1343.0 | True |
| 256 | histogram | CUDA global_atomic | 0.0295 | 0.0029 | 2218.9 | True |
| 256 | histogram | CUDA shared_privatized | 0.0139 | 0.0300 | 4718.9 | True |
| 256 | equalization | CPU sequential | 0.0666 | 0.0047 | 984.0 | True |
| 256 | equalization | CUDA (privatized hist + scan + LUT) | 0.0316 | 0.0132 | 2071.8 | True |
| 256 | gaussian | CPU sequential (direct 5x5) | 0.4554 | 0.0049 | 143.9 | True |
| 256 | gaussian | CPU sequential (separable) | 0.1153 | 0.0019 | 568.4 | True |
| 256 | gaussian | CUDA global | 0.0124 | 0.0162 | 5264.8 | True |
| 256 | gaussian | CUDA shared | 0.0124 | 0.0057 | 5278.4 | True |
| 256 | gaussian | CUDA separable | 0.0173 | 0.0068 | 3789.1 | True |
| 256 | sobel | CPU sequential | 0.1526 | 0.0024 | 429.5 | True |
| 256 | sobel | CUDA (fused magnitude+max, normalize) | 0.0225 | 0.0091 | 2909.1 | True |
| 512 | histogram | CPU sequential | 0.1997 | 0.0011 | 1312.7 | True |
| 512 | histogram | CUDA global_atomic | 0.0885 | 0.0017 | 2962.7 | True |
| 512 | histogram | CUDA shared_privatized | 0.0244 | 0.0178 | 10750.7 | True |
| 512 | equalization | CPU sequential | 0.3119 | 0.0295 | 840.5 | True |
| 512 | equalization | CUDA (privatized hist + scan + LUT) | 0.0436 | 0.0430 | 6008.1 | True |
| 512 | gaussian | CPU sequential (direct 5x5) | 1.8155 | 0.0304 | 144.4 | True |
| 512 | gaussian | CPU sequential (separable) | 0.4347 | 0.0058 | 603.0 | True |
| 512 | gaussian | CUDA global | 0.0172 | 0.0013 | 15240.9 | True |
| 512 | gaussian | CUDA shared | 0.0193 | 0.0170 | 13585.4 | True |
| 512 | gaussian | CUDA separable | 0.0266 | 0.0065 | 9846.2 | True |
| 512 | sobel | CPU sequential | 0.7472 | 0.0092 | 350.8 | True |
| 512 | sobel | CUDA (fused magnitude+max, normalize) | 0.0328 | 0.0250 | 8000.0 | True |
| 1024 | histogram | CPU sequential | 0.7738 | 0.0271 | 1355.1 | True |
| 1024 | histogram | CUDA global_atomic | 0.3235 | 0.0054 | 3241.0 | True |
| 1024 | histogram | CUDA shared_privatized | 0.0150 | 0.0127 | 69942.4 | True |
| 1024 | equalization | CPU sequential | 1.1577 | 0.0132 | 905.7 | True |
| 1024 | equalization | CUDA (privatized hist + scan + LUT) | 0.0398 | 0.0084 | 26372.6 | True |
| 1024 | gaussian | CPU sequential (direct 5x5) | 7.4348 | 0.1931 | 141.0 | True |
| 1024 | gaussian | CPU sequential (separable) | 2.1003 | 0.0556 | 499.3 | True |
| 1024 | gaussian | CUDA global | 0.0458 | 0.0117 | 22882.7 | True |
| 1024 | gaussian | CUDA shared | 0.0478 | 0.0016 | 21918.4 | True |
| 1024 | gaussian | CUDA separable | 0.0392 | 0.0131 | 26727.6 | True |
| 1024 | sobel | CPU sequential | 3.1264 | 0.1042 | 335.4 | True |
| 1024 | sobel | CUDA (fused magnitude+max, normalize) | 0.0551 | 0.0437 | 19023.5 | True |
| 2048 | histogram | CPU sequential | 3.4025 | 0.0925 | 1232.7 | True |
| 2048 | histogram | CUDA global_atomic | 1.2640 | 0.0474 | 3318.4 | True |
| 2048 | histogram | CUDA shared_privatized | 0.0236 | 0.0011 | 177966.1 | True |
| 2048 | equalization | CPU sequential | 4.5405 | 0.0456 | 923.8 | True |
| 2048 | equalization | CUDA (privatized hist + scan + LUT) | 0.0662 | 0.0042 | 63365.7 | True |
| 2048 | gaussian | CPU sequential (direct 5x5) | 29.2349 | 1.1826 | 143.5 | True |
| 2048 | gaussian | CPU sequential (separable) | 9.3710 | 0.2409 | 447.6 | True |
| 2048 | gaussian | CUDA global | 0.1556 | 0.0059 | 26947.4 | True |
| 2048 | gaussian | CUDA shared | 0.1656 | 0.0042 | 25335.3 | True |
| 2048 | gaussian | CUDA separable | 0.1155 | 0.0125 | 36303.0 | True |
| 2048 | sobel | CPU sequential | 13.1996 | 0.2469 | 317.8 | True |
| 2048 | sobel | CUDA (fused magnitude+max, normalize) | 0.1669 | 0.0118 | 25128.8 | True |
| 4096 | histogram | CPU sequential | 14.0565 | 0.2673 | 1193.6 | True |
| 4096 | histogram | CUDA global_atomic | 5.1962 | 0.1107 | 3228.8 | True |
| 4096 | histogram | CUDA shared_privatized | 0.0632 | 0.0010 | 265327.9 | True |
| 4096 | equalization | CPU sequential | 20.4492 | 0.5630 | 820.4 | True |
| 4096 | equalization | CUDA (privatized hist + scan + LUT) | 0.3178 | 0.0131 | 52785.1 | True |
| 4096 | gaussian | CPU sequential (direct 5x5) | 119.9871 | 4.6245 | 139.8 | True |
| 4096 | gaussian | CPU sequential (separable) | 37.4481 | 0.6534 | 448.0 | True |
| 4096 | gaussian | CUDA global | 0.6292 | 0.0136 | 26662.3 | True |
| 4096 | gaussian | CUDA shared | 0.6757 | 0.0080 | 24828.9 | True |
| 4096 | gaussian | CUDA separable | 0.5775 | 0.0148 | 29052.1 | True |
| 4096 | sobel | CPU sequential | 50.0400 | 0.4885 | 335.3 | True |
| 4096 | sobel | CUDA (fused magnitude+max, normalize) | 0.8305 | 0.0164 | 20202.2 | True |


## Block-size sweep

| kernel | block | grid | threads_per_block | median_ms | registers_per_thread | shared_bytes_per_block | theoretical_occupancy | occupancy_limiter | matches_cpu |
|---|---|---|---|---|---|---|---|---|---|
| gaussian global | 8x8 | 256x256 | 64 | 0.2393 | 40 | 0 | 1.00 | threads | True |
| gaussian shared | 8x8 | 256x256 | 64 | 0.1830 | 33 | 144 | 1.00 | threads | True |
| gaussian separable | 8x8 | 256x256 | 64 | 0.1361 | 22 | 0 | 1.00 | threads | True |
| sobel | 8x8 | 256x256 | 64 | 0.1954 | 30 | 128 | 1.00 | threads | True |
| gaussian global | 16x16 | 128x128 | 256 | 0.1587 | 40 | 0 | 1.00 | threads | True |
| gaussian shared | 16x16 | 128x128 | 256 | 0.1675 | 33 | 400 | 1.00 | threads | True |
| gaussian separable | 16x16 | 128x128 | 256 | 0.1217 | 22 | 0 | 1.00 | threads | True |
| sobel | 16x16 | 128x128 | 256 | 0.1710 | 30 | 128 | 1.00 | threads | True |
| gaussian global | 32x8 | 64x256 | 256 | 0.1716 | 40 | 0 | 1.00 | threads | True |
| gaussian shared | 32x8 | 64x256 | 256 | 0.1733 | 33 | 432 | 1.00 | threads | True |
| gaussian separable | 32x8 | 64x256 | 256 | 0.1167 | 22 | 0 | 1.00 | threads | True |
| sobel | 32x8 | 64x256 | 256 | 0.1715 | 30 | 128 | 1.00 | threads | True |
| gaussian global | 32x32 | 64x64 | 1024 | 0.2158 | 40 | 0 | 0.67 | threads | True |
| gaussian shared | 32x32 | 64x64 | 1024 | 0.2556 | 33 | 1296 | 0.67 | threads | True |
| gaussian separable | 32x32 | 64x64 | 1024 | 0.1733 | 22 | 0 | 0.67 | threads | True |
| sobel | 32x32 | 64x64 | 1024 | 0.2600 | 30 | 128 | 0.67 | threads | True |


## Histogram contention

| image | variant | largest_bin_fraction | median_ms | matches_cpu |
|---|---|---|---|---|
| MRI slice (large black background) | global_atomic | 0.390 | 1.2552 | True |
| MRI slice (large black background) | shared_privatized | 0.390 | 0.0246 | True |
| uniform random (all 256 bins) | global_atomic | 0.004 | 0.5130 | True |
| uniform random (all 256 bins) | shared_privatized | 0.004 | 0.0244 | True |
| constant image (1 bin, worst case) | global_atomic | 1.000 | 1.9988 | True |
| constant image (1 bin, worst case) | shared_privatized | 1.000 | 0.0307 | True |


## Transfers

| size | host_memory | direction | median_ms | bandwidth_gbs |
|---|---|---|---|---|
| 256 | pageable | H2D | 0.0133 | 4.92 |
| 256 | pageable | D2H | 0.0245 | 2.67 |
| 256 | pinned | H2D | 0.0128 | 5.13 |
| 256 | pinned | D2H | 0.0211 | 3.10 |
| 512 | pageable | H2D | 0.0350 | 7.48 |
| 512 | pageable | D2H | 0.0569 | 4.61 |
| 512 | pinned | H2D | 0.0268 | 9.78 |
| 512 | pinned | D2H | 0.0452 | 5.79 |
| 1024 | pageable | H2D | 0.1252 | 8.38 |
| 1024 | pageable | D2H | 0.1781 | 5.89 |
| 1024 | pinned | H2D | 0.0892 | 11.76 |
| 1024 | pinned | D2H | 0.1039 | 10.09 |
| 2048 | pageable | H2D | 0.3886 | 10.79 |
| 2048 | pageable | D2H | 0.5222 | 8.03 |
| 2048 | pinned | H2D | 0.3358 | 12.49 |
| 2048 | pinned | D2H | 0.3432 | 12.22 |
| 4096 | pageable | H2D | 1.6370 | 10.25 |
| 4096 | pageable | D2H | 1.9000 | 8.83 |
| 4096 | pinned | H2D | 1.3099 | 12.81 |
| 4096 | pinned | D2H | 1.2960 | 12.95 |
