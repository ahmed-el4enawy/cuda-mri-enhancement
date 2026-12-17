# Team 12 – CUDA-Accelerated MRI Image Enhancement Pipeline

**CUDA-Accelerated MRI Image Enhancement Pipeline Using Histogram Equalization, Gaussian Denoising, and Sobel Edge Detection**

Cairo University – Faculty of Engineering · SBE 4030 – Applied Parallel Computing in Medical Fields · **TEAM 12**

| Member |
|---|
| Ahmed Salah Gioshi Elshenawy |
| Ahmed Wael Shenif Mahmoud |
| Ahmed Hashem Ahmed Saleh |
| Mohamed El Sayed Abdelaziz El Sayed |
| Abdullah Mohamed Khalifa Mansour |

---

## Overview

Brain MRI slices have low global contrast, acquisition noise and clinically important boundaries. This project enhances 8-bit axial brain MRI slices with a three-stage pipeline:

```
uint8 slice ─► 1. Histogram equalization ─► 2. Gaussian 5×5 denoising ─► 3. Sobel edge detection ─► uint8 edge map
               (histogram → CDF → LUT)        (σ = 1 px, clamp borders)      (Gx, Gy, |G|, normalise)
```

It is implemented twice:

* **Sequential CPU reference**: explicit per-pixel loops compiled with Numba (`@njit`, single thread, no fast-math). [src/mri_enhance/cpu_reference.py](src/mri_enhance/cpu_reference.py)
* **CUDA-parallel implementation**: 10 of our own CUDA C kernels in [src/mri_enhance/kernels/](src/mri_enhance/kernels/), driven from Python by **PyCUDA** (NVCC), or by **CuPy RawModule** (NVRTC) when PyCUDA is unavailable. CuPy is used only as a driver: compile, launch, copy, events.

Both produce **bit-identical** output: every stage uses integer arithmetic, except the Sobel normalisation, which uses identical IEEE float32 operations. The tests check this with exact equality.

**Main deliverables**

| Deliverable | Path |
|---|---|
| Google Colab notebook (submission) | [notebooks/Team12_CUDA_MRI_Enhancement.ipynb](notebooks/Team12_CUDA_MRI_Enhancement.ipynb) |
| Notebook executed end-to-end (evidence: Colab T4 and local RTX 4060) | [notebooks/executed/](notebooks/executed/) |
| 10-minute presentation (.pptx + .pdf) + speaker notes | [presentation/](presentation/) |
| Measured results and figures | [benchmarks/results/colab_t4/](benchmarks/results/colab_t4/) (Colab), [benchmarks/results/rtx4060_local/](benchmarks/results/rtx4060_local/) (local) |
| Project status and submission checklist | [FINAL_PROJECT_STATUS.md](FINAL_PROJECT_STATUS.md) |

## Technologies

Python 3.10+, NumPy, Numba (sequential CPU), CUDA C (kernels), PyCUDA / CuPy (host driver), pandas, matplotlib, nibabel, Pillow, SciPy (independent test reference), pytest, python-pptx, nbformat.

## Dataset

[IXI brain MRI dataset](https://brain-development.org/ixi-dataset/), T2-weighted, CC BY-SA 3.0. The 3.6 GiB archive is **streamed** and only the first 3 subjects (~20 MB) are kept. One axial slice per subject is mapped to 8 bits using the documented rule `[0, p99.5] → [0, 255]`. See [data/README.md](data/README.md).

## Running

### Google Colab (submission environment)
1. Upload `notebooks/Team12_CUDA_MRI_Enhancement.ipynb` to Colab.
2. `Runtime → Change runtime type → GPU` (T4 is fine).
3. `Runtime → Run all`. The first cell installs PyCUDA (~1–2 min). The notebook downloads the IXI subset, validates CPU = GPU, runs all benchmarks, draws all figures and zips `results/` for download.

### Local machine (NVIDIA GPU required for the CUDA part)
```bash
bash scripts/setup.sh                 # pip install -r requirements.txt (+ PyCUDA or CuPy)
bash scripts/run_tests.sh             # pytest: CPU vs NumPy/SciPy, GPU vs CPU
bash scripts/run_benchmarks.sh        # all experiments -> benchmarks/results/<gpu>/
python scripts/build_notebook.py      # regenerate the notebook from src/
python scripts/build_presentation.py  # regenerate the deck from measured results
```
`MRI_CUDA_BACKEND=pycuda|cupy` forces a host driver. Without `nvcc` (e.g. Windows without the CUDA toolkit) use `pip install "cupy-cuda12x[ctk]"`.

## Implementation summary

| Stage | CPU (sequential) | CUDA kernels | Parallel pattern / memory |
|---|---|---|---|
| Histogram | one pass, `hist[v] += 1` | `histogram_global_atomic`, `histogram_shared_privatized` | scatter + global atomics; per-block shared-memory histogram, grid-stride loop |
| Equalization | running-sum CDF, integer LUT, mapping | `equalization_build_lut` (1 block × 256), `apply_lut` | Hillis–Steele scan in shared memory; LUT staged in shared memory |
| Gaussian 5×5 | direct (25 MAC/px) and separable (10 MAC/px) | `gaussian5x5_global`, `gaussian5x5_shared`, `gaussian_row_pass` + `gaussian_col_pass` | stencil; weights in constant memory; (Bx+4)×(By+4) shared tile with halo; separable uint16 intermediate |
| Sobel | integer gradients, running max, float32 normalisation | `sobel_magnitude`, `sobel_normalize` | stencil + warp-shuffle / shared-memory max reduction, 1 `atomicMax` per block |

The GPU pipeline uploads once, runs all kernels on device-resident buffers and downloads once. Details: [docs/cuda_implementation.md](docs/cuda_implementation.md).

## Testing

`433` pytest cases pass on the RTX 4060 (CPU vs independent NumPy/SciPy references; every kernel, variant and block shape vs CPU on 13 image types, including 1×1, non-square, non-multiples of the block size, constant, low/high-contrast, noisy and sharp-step images, plus a real IXI slice). See [tests/](tests/).

## Results

Measured by the notebook / `benchmarks/run_benchmarks.py` (medians; GPU 50 runs, CPU 7 runs; CPU = one core, sequential). Every GPU output equals the CPU output exactly.

**Google Colab: Tesla T4, PyCUDA + NVCC 13.0 (submission run)**, 2 vCPU Xeon @ 2.0 GHz, 308/308 comparisons exact. Full results: [benchmarks/results/colab_t4/](benchmarks/results/colab_t4/), executed notebook: [notebooks/executed/](notebooks/executed/).

| Image | CPU pipeline | GPU kernels | GPU end-to-end | Speed-up (kernels) | Speed-up (end-to-end) | Transfers share |
|---|---|---|---|---|---|---|
| 256² | 1.52 ms | 0.110 ms | 0.173 ms | 13.8× | 8.8× | 36 % |
| 1024² | 21.45 ms | 0.169 ms | 0.820 ms | 127.2× | 26.2× | 79 % |
| 2048² | 86.91 ms | 0.656 ms | 2.571 ms | 132.5× | 33.8× | 74 % |
| 4096² | 387.09 ms | 3.187 ms | 10.444 ms | 121.4× | 37.1× | 69 % |

**Local: GeForce RTX 4060, CuPy/NVRTC 12.9**, i5-12400F single core, 51/51 comparisons exact. Full results: [benchmarks/results/rtx4060_local/](benchmarks/results/rtx4060_local/) ([SUMMARY.md](benchmarks/results/rtx4060_local/SUMMARY.md)).

| Image | CPU pipeline | GPU kernels | GPU end-to-end | Speed-up (kernels) | Speed-up (end-to-end) | Transfers share |
|---|---|---|---|---|---|---|
| 256² | 0.643 ms | 0.083 ms | 0.128 ms | 7.8× | 5.0× | 35 % |
| 1024² | 11.48 ms | 0.127 ms | 0.464 ms | 90.2× | 24.7× | 72 % |
| 2048² | 46.82 ms | 0.414 ms | 1.342 ms | 113.1× | 34.9× | 69 % |
| 4096² | 185.43 ms | 1.880 ms | 6.033 ms | 98.6× | 30.7× | 67 % |

Key findings (both GPUs): (1) for large images **PCIe transfers dominate** the GPU end-to-end time (67–79 % at ≥ 1024²); (2) shared-memory **privatization** made the histogram 15× (T4) and 51× (RTX 4060) faster by removing atomic contention on the MRI background; (3) the **separable** Gaussian was the fastest variant at ≥ 1024²; (4) **shared-memory tiling depends on the GPU**: 3–13 % *faster* than the cached global kernel on the T4, but 4–12 % *slower* on the RTX 4060, whose larger L2 cache already captures the reuse (see [docs/optimization_and_results.md](docs/optimization_and_results.md)); (5) 256-thread blocks (32×8, 16×16) were best.

Sub-millisecond timings vary by roughly ±10–20 % between runs (the RTX 4060 also drives the desktop display; Colab GPUs are shared). The notebook regenerates every number and its discussion from its own run. The presentation in [presentation/](presentation/) (`.pptx` and `.pdf`) shows the Colab T4 run.

## Repository structure
```
src/mri_enhance/        config, data (IXI streaming), cpu_reference, gpu_backend, cuda_pipeline,
                        kernels/*.cu, metrics, validation, benchmark, analysis, plots
tests/                  pytest suite (CPU reference + CUDA)
benchmarks/             run_benchmarks.py, results/<gpu>/ (CSV, JSON, figures, SUMMARY.md)
notebooks/              Colab notebook (+ executed copy)
presentation/           .pptx, speaker_notes.md
docs/                   architecture, algorithms, CUDA implementation, optimisation & results,
                        methodology, Q&A preparation, task tracker
scripts/                build_notebook.py, build_presentation.py, setup/run scripts
data/                   README (dataset), samples/ (3 extracted 8-bit slices + metadata)
```
