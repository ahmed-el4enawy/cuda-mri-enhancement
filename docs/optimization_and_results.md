# Optimisation and results

All numbers come from the Google Colab run (Tesla T4, PyCUDA + NVCC 13.0, one Xeon @ 2.0 GHz thread as the sequential baseline; median of 50 GPU / 7 CPU runs, 3 CPU runs at 4096²). Raw tables and figures: `benchmarks/results/colab_t4/`. The executed notebook is `submission/Team12_CUDA_MRI_Enhancement.ipynb`. The notebook regenerates the same tables and its own discussion text on every run.

Platform: 40 SMs, 4 MB L2, 320 GB/s nominal peak, 1024 threads/SM. 308/308 CPU-vs-GPU comparisons were bit-exact.

## Full pipeline (HE → Gaussian (shared) → Sobel)
| Size | CPU ms | GPU kernels ms | GPU end-to-end ms | Speed-up kernels | Speed-up end-to-end | Transfers share |
|---|---|---|---|---|---|---|
| 256² | 1.516 | 0.110 | 0.173 | 13.8× | 8.8× | 36 % |
| 512² | 5.330 | 0.118 | 0.300 | 45.1× | 17.7× | 58 % |
| 1024² | 21.45 | 0.169 | 0.820 | 127.2× | 26.1× | 79 % |
| 2048² | 86.91 | 0.656 | 2.571 | 132.5× | 33.8× | 74 % |
| 4096² | 387.09 | 3.187 | 10.444 | 121.4× | 37.0× | 69 % |

The GPU output matched the CPU output exactly at every size.

## Optimisations evaluated
| Optimisation | Result (measured) | Explanation |
|---|---|---|
| Histogram: shared-memory privatisation + grid-stride loop vs global atomics | **15× faster** on the MRI slice (0.129 vs 1.922 ms at 2048²) | 39 % of the slice is background, so global atomics serialise on bin 0. Private per-block histograms use fast on-chip atomics. A constant image (worst case) gives 3.510 vs 0.154 ms. |
| Gaussian: shared-memory tile with halo vs global | 3–13 % *faster* in the per-operation test at ≥ 256² (0.286 vs 0.313 ms at 2048²), but **not stable**: in the separate full-pipeline variant run at 4096² the order was reversed (see below) | The tile adds explicit reuse (and a halo of 56 % extra loads for 16×16), the global kernel relies on L1/L2. The gap is small relative to run-to-run variation on a shared Colab GPU. |
| Gaussian: separable (row + column passes) | **Fastest in the per-operation test at ≥ 1024²**: 1.25–1.40× faster than global (0.251 vs 0.313 ms at 2048²); 110 GB/s (34 % of peak) at 4096² | 10 instead of 25 loads/MACs per pixel. Cost: a uint16 intermediate. Also 2.7–4.7× faster on the CPU at ≥ 1024². |
| Block size sweep 8×8 / 16×16 / 32×8 / 32×32 | 32×8 (256 threads) was best for every kernel (global Gaussian 0.228 ms). 8×8 was worst for the global and separable Gaussian and for Sobel (0.533 ms for global), 32×32 for the shared Gaussian. | Coalescing: a warp should span one row. Theoretical occupancy is 1.0 for every configuration on the T4. |
| Device-resident pipeline | 2 PCIe transfers per slice instead of 6 | Transfers are already 69–79 % of the end-to-end time at ≥ 1024². |
| Pinned host memory | H2D 12.0 vs 4.8 GB/s pageable at 4096² | DMA directly from page-locked memory. |
| Sobel max: warp shuffle + shared + 1 atomic/block | One global atomic per block instead of per pixel | Normalisation also stays on the device (no host round-trip). |

**Caveat on the Gaussian variants.** The full-pipeline comparison of the three Gaussian variants at 4096² (`pipeline_gaussian_variants.csv`) measured the Gaussian stage at 0.915 ms (global), 1.250 ms (shared) and 0.858 ms (separable). That contradicts the per-operation test, where shared was ~11 % faster than global at 4096². Both runs are valid measurements taken minutes apart on a shared GPU, so the only conclusion we draw is: *tiling gives no reliable gain on the T4, and the separable kernel is the one consistently fast variant (fastest or tied in both tests)*.

## Bottlenecks, most important first
1. **PCIe transfers:** 69–79 % of end-to-end time for images ≥ 1024². Remedy: overlap copies with computation using streams over a volume of slices (future work).
2. **Memory instructions and traffic in the stencils.** Sobel is the heaviest kernel stage at 4096² (1.262 of 3.187 ms) because it writes and re-reads a 4-byte |G|² per pixel.
3. **Atomic contention** (removed by privatisation).
4. **Launch overhead** for images ≤ 512², where 6 kernel launches + 2 memsets take as long as the work itself.

## Limitations
* Colab GPUs are shared and their clocks vary, so sub-millisecond timings change between sessions (about ±10–20 %). Re-run the notebook rather than compare single numbers across sessions.
* The CPU baseline is a single Xeon thread by design; Colab's 2-vCPU Xeon is slower than a modern desktop core, which inflates the speed-up compared with a faster CPU. A parallel CPU version is out of scope.
* 2-D slices only: no 3-D volumes, no multi-slice streaming.
* Images larger than 256² are bicubic resamples of real slices (the workload changes, the content does not).
* Visual quality is assessed by simple region statistics (background std, edge ratio), not by radiologists. The pipeline is a teaching example, **not a clinical tool**.
* Results come from one Colab session on one GPU model; other GPUs may rank the variants differently (e.g., the tiling result depends on cache size).
