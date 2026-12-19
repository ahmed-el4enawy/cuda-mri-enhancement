# Q&A preparation: Team 12

Short answers for the presentation discussion. All numbers are from our Google Colab run (Tesla T4).

**Why these three algorithms?**
They form a classic enhancement chain: contrast (HE), noise (Gaussian), structure (Sobel). They also cover three different parallel patterns: atomic scatter plus scan, stencil, and stencil plus reduction.

**How do you know the GPU results are correct?**
The CPU code is checked against NumPy/SciPy. The GPU is checked against the CPU with **exact equality** for every kernel variant, block size, pipeline order and 13 test images, including 1×1, odd sizes, constant and binary images. 433 pytest tests pass. Exactness is possible because all arithmetic is integer (binomial Gaussian, integer LUT) or identical float32 operations (Sobel normalisation).

**Is the CPU baseline fair?**
Yes. It is compiled (Numba `@njit`) and single-threaded, with the same algorithm. An interpreted Python loop would be far slower and exaggerate the speed-up. We also report end-to-end speed-up including transfers.

**Why is the speed-up small at 256×256?**
65,536 threads is only 1.6× the 40,960 threads the T4 can hold, so each kernel takes microseconds, which is comparable to its launch cost. The 6 kernel launches + 2 memsets dominate. That gives 13.8× (kernels) and 8.8× (end-to-end).

**Why does the speed-up drop from 2048² to 4096²?**
The kernel time grows slightly faster than the pixel count (132× → 121×). Likely cause (not separately measured): the 4096² working set is far larger than the T4's 4 MB L2, so more traffic goes to DRAM; run-to-run variation on a shared Colab GPU also matters at this scale.

**Did the shared-memory Gaussian help?**
Only slightly, and not reliably. In the per-operation test the tiled kernel was 3–13 % faster than the plain global-memory kernel on the T4, but in a separate full-pipeline run at 4096² the order was reversed. The gap is small compared with run-to-run variation on a shared GPU, and whether tiling helps depends on the GPU's caches (L1/L2 already capture much of the 5×5 reuse). The separable version reduces the *number* of loads (25 → 10) and was the consistently fast variant (1.25–1.40× faster than global at ≥ 1024²). Lesson: measure, don't assume.

**What is the biggest bottleneck?**
PCIe transfers: 69–79 % of end-to-end time at ≥ 1024². The fix is to keep data on the GPU (done) and to overlap copies with computation using CUDA streams across slices (future work).

**How does the histogram avoid race conditions?**
`atomicAdd`. The global version suffers contention because 39 % of pixels are background in one bin. The privatised version counts in shared memory per block, then merges with ≤ 256 global atomics per block, and is 15× faster on the T4.

**How is the CDF computed in parallel?**
A Hillis–Steele inclusive scan in one 256-thread block. It takes 8 steps with double-buffered shared memory and a `__syncthreads()` per step. The work is tiny (256 values), so a single block is enough.

**Which block size is best and why?**
256 threads, 32×8 on the T4 (best for every kernel). With 8×8 a warp spans 4 rows, which hurts coalescing. Theoretical occupancy is 1.0 for all four shapes on the T4 (1024 threads/SM), so the difference comes from memory access, not occupancy.

**Does the order of HE and Gaussian matter?**
Yes. HE amplifies background noise. On our 3 IXI slices, HE → Gaussian left less background variation (std 21–26 vs 26–38) and a higher tissue/background edge ratio. That is why HE runs first by default. The order is configurable.

**Did you use library functions instead of your own kernels?**
No. All 10 kernels are our own CUDA C. PyCUDA or CuPy is used only to compile, allocate, copy, launch and time.

**PyCUDA vs CuPy, why two backends?**
The kernels are identical. PyCUDA/NVCC is used on Colab. CuPy/NVRTC is an optional fallback for machines without `nvcc`; the reported results all use PyCUDA/NVCC on Colab. The backend runs a self-test kernel and falls back automatically.

**What would you do next?**
* CUDA streams over a volume of slices to hide transfers.
* Fuse Sobel normalisation with the next consumer.
* 3-D filters.
* Adaptive HE (CLAHE).
* Real-time display.
