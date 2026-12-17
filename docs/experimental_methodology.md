# Experimental methodology

## Hardware and software of the reference run (`benchmarks/results/rtx4060_local/metadata.json`)
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 (Ada, CC 8.9), 24 SMs, 8 GB, 1536 threads/SM, 24 MB L2, nominal peak ≈ 272 GB/s |
| CPU | Intel Core i5-12400F, 12 logical cores. The baseline uses **1 thread** |
| OS | Windows 11 (reported as "Windows 10" by Python), NVIDIA driver 621.47 (CUDA 13.5 UMD) |
| CUDA host driver | CuPy `RawModule`, compiled with NVRTC 12.9 (no CUDA toolkit or nvcc installed on this machine) |
| CPU compiler | Numba (`@njit`, no `parallel`, no `fastmath`) |
| Python | 3.11.5 (exact package versions: `pip freeze` of the environment; `requirements.txt` gives the minimum versions) |

### Second platform: Google Colab (`benchmarks/results/colab_t4/metadata.json`)
| Item | Value |
|---|---|
| GPU | Tesla T4 (Turing, CC 7.5), 40 SMs, 15 GB, 1024 threads/SM, 4 MB L2, nominal peak ≈ 320 GB/s |
| CPU | Intel Xeon @ 2.00 GHz, 2 logical cores. The baseline uses **1 thread** |
| CUDA host driver | PyCUDA + NVCC (CUDA 13.0, V13.0.88), driver CUDA 13.0 |
| Python | 3.13 (Numba 0.64, NumPy 2.4) |

The Colab notebook uses PyCUDA + NVCC; the local run uses CuPy + NVRTC. The **kernels are identical**; only the host driver and compiler front-end differ. The same repeats, warm-up and statistics apply to both runs.

## Procedure
* **Workloads:** IXI slice 256² (native) and bicubic resamples at 512², 1024², 2048², 4096².
* **CPU timing:** `time.perf_counter()` around one call; 1 untimed warm-up after JIT compilation; 7 timed runs (3 at 4096²); median reported, plus mean, std and min.
* **GPU kernel timing:** a CUDA event pair around the launch(es), on the GPU stream; elapsed time is read with `cudaEventElapsedTime`. It excludes Python overhead and transfers.
* **GPU end-to-end:** events around H2D + all kernels + D2H; host wall-clock is reported separately (`gpu_wall_ms`).
* **Warm-up:** at least 3 launches **and** ≥ 150 ms of the same work before timing, so the GPU leaves its idle clock state (found necessary: without it, a 512² run was slower than a 1024² run).
* **Repeats:** 50 GPU repetitions; median reported.
* **Excluded from timing:** kernel compilation, device allocation (done once per size), data loading.
* **Correctness during timing:** every timed GPU result is compared with the CPU result (`matches_cpu` column).
* **Metrics:** speed-up = CPU / GPU; throughput = pixels / time; effective bandwidth = minimum bytes moved / kernel time (bytes per pixel in `benchmark.BYTES_PER_PIXEL`); theoretical occupancy from registers and shared memory (`gpu_backend.theoretical_occupancy`).

## Threats to validity
* The RTX 4060 also drives the Windows desktop (WDDM, other processes using it), so sub-millisecond timings vary by about ±10–20 % between runs. For ≤ 512² the three Gaussian variants differ by less than that, so their ranking there is treated as noise.
* The CPU baseline is single-threaded by design (the project asks for a *sequential* implementation). A multi-core CPU would be up to about 12× faster.
* Resampled images change the workload, not the image statistics (the histogram shape of a resample is similar to the original).
* Colab GPUs are shared and their clocks vary, so re-run the notebook rather than compare single numbers across sessions.

## Reproducing
```bash
python benchmarks/run_benchmarks.py --tag <name>         # ~30 s on the RTX 4060
python scripts/build_presentation.py --results benchmarks/results/<name>
```
or run the notebook on Colab and download `team12_results.zip`.
