# Project status: Team 12

**CUDA-Accelerated MRI Image Enhancement Pipeline Using Histogram Equalization, Gaussian Denoising, and Sobel Edge Detection**
SBE 4030 – Applied Parallel Computing in Medical Fields · Cairo University – Faculty of Engineering

## Summary
All deliverables are complete. The notebook was executed on **Google Colab (Tesla T4, PyCUDA + NVCC 13.0)**: 43/43 code cells ran without errors and all 308 CPU-vs-GPU comparisons were bit-exact. Every reported result, figure and presentation number comes from that run.

## Deliverables
| Requirement | Where | Status |
|---|---|---|
| Sequential implementation | `src/mri_enhance/cpu_reference.py` | Done, tested against NumPy/SciPy |
| CUDA implementation (10 kernels, own code) | `src/mri_enhance/kernels/*.cu`, `gpu_backend.py`, `cuda_pipeline.py` | Done, exact match with the CPU |
| Kernel configuration and algorithm explanation | notebook, `docs/cuda_implementation.md`, `docs/algorithms.md` | Done |
| Timing analysis, figures, tables, speed-up analysis | `benchmarks/results/colab_t4/`, `docs/optimization_and_results.md` | Done (measured) |
| Google Colab notebook (Team 12 in the title) | `submission/Team12_CUDA_MRI_Enhancement.ipynb` | Executed on Colab |
| 10-minute presentation (Team 12 in the title) | `submission/Team12_CUDA_MRI_Enhancement_Presentation.pptx` and `.pdf` | 17 slides |

## Verification
* **Colab run:** 43/43 code cells, 0 errors, 308/308 comparisons exact (`benchmarks/results/colab_t4/correctness.csv`).
* **Automated tests:** 433 pytest cases pass (CPU vs NumPy/SciPy; every kernel, variant and block shape vs CPU on 13 image types). They were run on a local CUDA workstation and were not re-run on Colab.
* **Presentation:** schema-validated and rendered to PDF with LibreOffice; numbers are read from the Colab results by `scripts/build_presentation.py`.
* **Edited text in the notebook:** after the Colab run, a few sentences were corrected in the saved notebook (the number of kernel launches per pipeline run, "6 kernel launches + 2 memsets", and one static sentence about shared-memory tiling). No measured value was changed.

## Key results (Colab T4 vs one Xeon core)
| Size | CPU ms | GPU kernels ms | GPU end-to-end ms | Speed-up kernels / end-to-end |
|---|---|---|---|---|
| 256² | 1.52 | 0.110 | 0.173 | 13.8× / 8.8× |
| 1024² | 21.45 | 0.169 | 0.820 | 127.2× / 26.2× |
| 2048² | 86.91 | 0.656 | 2.571 | 132.5× / 33.8× |
| 4096² | 387.09 | 3.187 | 10.444 | 121.4× / 37.1× |

* Privatized histogram: 15× faster than global atomics.
* Separable Gaussian: 1.25–1.40× faster than the global kernel at ≥ 1024².
* Shared-memory tiling: 3–13 % faster in the per-operation test, but the separate 4096² full-pipeline run showed the reverse, so no reliable gain is claimed.
* PCIe transfers: 69–79 % of end-to-end time at ≥ 1024².

## Limitations
* The CPU baseline is single-threaded by design, and Colab's CPU is slow, which inflates the speed-up.
* Colab GPUs are shared, so sub-millisecond timings vary by ±10–20 % between sessions.
* 2-D slices only; sizes above 256² are bicubic resamples of real slices.
* Educational pipeline, not a clinical tool.

## Reproduction
```bash
bash scripts/setup.sh
bash scripts/run_tests.sh
bash scripts/run_benchmarks.sh --tag <name>
python scripts/build_notebook.py                                   # -> build/
python scripts/build_presentation.py --results benchmarks/results/<name>
```
