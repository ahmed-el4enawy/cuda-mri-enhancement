# System architecture

```
                         ┌──────────────────────── src/mri_enhance ────────────────────────┐
 IXI tar (HTTPS) ──────► │ data.py         stream 3 volumes → axial slice → uint8 PNG+JSON │
                         │ config.py       kernel weights, pipeline order, launch defaults │
                         │                                                                 │
                         │ cpu_reference.py  SEQUENTIAL: Numba @njit loops (1 thread)      │
                         │                                                                 │
                         │ gpu_backend.py   host driver: PyCudaBackend | CupyBackend        │
                         │   compile(.cu) · alloc · memcpy · launch(grid,block,smem) · events│
                         │ kernels/*.cu     10 CUDA C kernels (our own)                    │
                         │ cuda_pipeline.py CudaEnhancer: buffers, launch config, pipeline │
                         │                                                                 │
                         │ metrics.py / validation.py   CPU-vs-GPU comparison             │
                         │ benchmark.py      CPU timers, CUDA-event timers, experiments    │
                         │ analysis.py       findings + discussion generated from data     │
                         │ plots.py          figures generated from result tables          │
                         └─────────────────────────────────────────────────────────────────┘
        tests/ (pytest) ─┘          benchmarks/run_benchmarks.py ─► results/<gpu>/*.csv, figures, SUMMARY.md
 scripts/build_notebook.py ─► build/*.ipynb (inlines src/ + kernels); the executed copy is in submission/
 scripts/build_presentation.py ─► submission/*.pptx + .pdf (reads benchmarks/results/<run>/)
```

## Design decisions
| Decision | Reason |
|---|---|
| One source of truth, notebook generated from `src/` | The Colab notebook must be self-contained, but two hand-maintained copies would drift. `build_notebook.py` inlines the tested modules verbatim (only package-relative imports are removed) and writes the kernels with `%%writefile`. |
| Integer arithmetic everywhere (binomial Gaussian, integer LUT) | Lets CPU and GPU be compared with **exact equality**. Any difference is a bug, not rounding. |
| Numba for the sequential baseline | Compiled single-thread loops are a fair baseline. An interpreted Python loop would be far slower and exaggerate the speed-up. |
| Two host drivers, same kernels | PyCUDA is the course tool, used on Colab. CuPy/NVRTC is an optional fallback that runs the identical `.cu` code on machines without `nvcc` (not used for the reported results). `get_backend()` self-tests a kernel before use. |
| Device-resident pipeline | Intermediates never leave the GPU: 2 PCIe transfers per slice instead of 6. |
| Buffers allocated once per size | `cudaMalloc` is a one-off cost and is kept out of timed regions. |
| Results → tables → figures/text | Figures, findings, discussion and slides are generated from saved CSVs, so no number is typed by hand. |

## Data flow for one slice (GPU)
1. `copy_htod(stages[0], img)`: H2D.
2. Equalize: `memset(hist)` → `histogram_shared_privatized` → `equalization_build_lut` → `apply_lut` → `stages[1]`.
3. Gaussian: `gaussian5x5_shared` (or global / row+col) → `stages[2]`.
4. Sobel: `memset(max)` → `sobel_magnitude` → `sobel_normalize` → `stages[3]`.
5. `copy_dtoh(final, stages[3])`: D2H. CUDA events are recorded between every step.

Device memory for a W×H image: 4 × W·H (uint8 stage images) + 2 × W·H (uint16 tmp) + 4 × W·H (uint32 |G|²) + 2.3 KB. That is about 40 MiB for 2048².
