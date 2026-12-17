# Optimisation and results

The tables below come from `benchmarks/results/rtx4060_local/` (RTX 4060 vs a single i5-12400F core, median of 50 GPU / 7 CPU runs). The section *Second GPU: Colab Tesla T4* gives the submission run from `benchmarks/results/colab_t4/` and the differences between the two GPUs. The full generated discussion is in [SUMMARY.md](../benchmarks/results/rtx4060_local/SUMMARY.md). A Colab run produces the same tables for its GPU.

## Full pipeline (HE → Gaussian (shared) → Sobel)
| Size | CPU ms | GPU kernels ms | GPU end-to-end ms | Speed-up kernels | Speed-up end-to-end | Transfers share |
|---|---|---|---|---|---|---|
| 256² | 0.643 | 0.083 | 0.128 | 7.8× | 5.0× | 35 % |
| 512² | 2.855 | 0.061 | 0.182 | 46.9× | 15.7× | 62 % |
| 1024² | 11.48 | 0.127 | 0.464 | 90.2× | 24.7× | 72 % |
| 2048² | 46.82 | 0.414 | 1.342 | 113.1× | 34.9× | 69 % |
| 4096² | 185.43 | 1.880 | 6.033 | 98.6× | 30.7× | 67 % |

The GPU output matched the CPU output exactly at every size (`matches_cpu = True`, 51/51 correctness checks).

## Optimisations evaluated
| Optimisation | Result (measured) | Explanation |
|---|---|---|
| Histogram: shared-memory privatisation + grid-stride loop vs global atomics | **51× faster** on the MRI slice (0.025 vs 1.255 ms at 2048²) | 39 % of the slice is background, so global atomics serialise on bin 0. Private per-block histograms use fast on-chip atomics. |
| Gaussian: shared-memory tile with halo vs global | **Not faster** (+4–12 % slower at ≥ 512²) | L1 and the 24 MB L2 already capture the neighbourhood reuse. The tile adds halo loads (56 % for 16×16), a load loop and a barrier. |
| Gaussian: separable (row + column passes) | **Fastest** at ≥ 1024² (0.116 vs 0.156 ms at 2048²; 174 GB/s at 4096²) | 10 instead of 25 loads/MACs per pixel. Cost: a uint16 intermediate. Also 3.2× faster on the CPU. |
| Block size sweep 8×8 / 16×16 / 32×8 / 32×32 | 256-thread blocks were best. 8×8 was worst for the global Gaussian (0.239 ms). 32×32 was worst for the others (occupancy 0.67). | Coalescing (row width of a warp) and occupancy (1536 threads/SM fits one 1024-thread block). |
| Device-resident pipeline | 2 PCIe transfers per slice instead of 6 | Transfers are already 67–72 % of the end-to-end time at ≥ 1024². |
| Pinned host memory | H2D 12.8 vs 10.2 GB/s at 4096² | DMA directly from page-locked memory. |
| Sobel max: warp shuffle + shared + 1 atomic/block | One global atomic per block instead of per pixel | Normalisation also stays on the device (no host round-trip). |

## Bottlenecks, most important first
1. **PCIe transfers:** about 69 % of end-to-end time for large images. Remedy: overlap copies with computation using streams over a volume of slices.
2. **Memory instructions and traffic in the stencils.** Sobel is the heaviest stage at 4096² (0.825 of 1.880 ms) because it writes and re-reads a 4-byte |G|² per pixel.
3. **Atomic contention** (removed by privatisation).
4. **Launch overhead** for images ≤ 512², where 6 kernel launches + 2 memsets take as long as the work itself.

## Limitations
* The reference GPU also drives the desktop display, so sub-millisecond timings vary by ±10–20 % between runs.
* The CPU baseline is single-threaded by design. A parallel CPU version is out of scope.
* 2-D slices only: no 3-D volumes, no multi-slice streaming.
* Images larger than 256² are bicubic resamples of real slices (the workload changes, the content does not).
* Visual quality is assessed by simple region statistics (background std, edge ratio), not by radiologists. The pipeline is a teaching example, **not a clinical tool**.
* The two runs use different host drivers (PyCUDA + NVCC on Colab, CuPy + NVRTC locally) with identical kernels. Colab GPUs are shared, so absolute timings vary between sessions.

## Second GPU: Colab Tesla T4 (PyCUDA + NVCC 13.0)
Executed in the Colab notebook (40 SMs, 4 MB L2, 320 GB/s peak, Xeon 2.0 GHz single thread; 308/308 CPU-vs-GPU comparisons exact). Full tables and figures: `benchmarks/results/colab_t4/`.

| Size | CPU ms | GPU kernels ms | GPU end-to-end ms | Speed-up kernels | Speed-up end-to-end | Transfers share |
|---|---|---|---|---|---|---|
| 256² | 1.52 | 0.110 | 0.173 | 13.8× | 8.8× | 36 % |
| 1024² | 21.45 | 0.169 | 0.820 | 127.2× | 26.2× | 79 % |
| 2048² | 86.91 | 0.656 | 2.571 | 132.5× | 33.8× | 74 % |
| 4096² | 387.09 | 3.187 | 10.444 | 121.4× | 37.1× | 69 % |

What differs between the two GPUs (all measured):
* **Shared-memory tiled Gaussian:** 3–13 % *faster* than the global kernel on the T4 (4 MB L2), but 4–12 % *slower* on the RTX 4060 (24 MB L2). With a small cache, the tile's explicit reuse pays off. With a large cache, the hardware already provides it. This is the main reason we report both runs.
* **Separable Gaussian:** fastest at ≥ 1024² on both (1.25–1.40× vs global on the T4).
* **Histogram privatization:** 15× faster than global atomics on the T4 (1.922 vs 0.129 ms), 51× on the RTX 4060.
* **Block size:** 32×8 (256 threads) was best for every kernel on the T4. Theoretical occupancy is 1.0 for all configurations on the T4 (1024 threads/SM), unlike the RTX 4060, where 32×32 lowers it to 0.67.
* **PCIe:** pinned memory 12.0 vs 4.8 GB/s pageable on the T4.
* **Speed-up:** higher on the T4 because Colab's CPU is about 2× slower than the i5-12400F, while the GPU time is also longer. Compare each GPU with its own CPU, not across machines.
