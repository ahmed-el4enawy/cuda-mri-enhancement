"""
build_notebook.py - assemble notebooks/Team12_CUDA_MRI_Enhancement.ipynb.

The notebook must be self-contained (Colab cannot see this repository), but
we do not want two diverging copies of the code. This script therefore
INLINES the tested source files from src/mri_enhance/ into notebook cells:

  * Python modules are copied verbatim, except that package-relative imports
    ("from .x import y") are removed (everything lives in one namespace) and
    Numba's on-disk cache flag is dropped.
  * CUDA kernels are written to disk with %%writefile cells, so the notebook
    shows the full CUDA C source and compiles exactly those files.

Usage:  python scripts/build_notebook.py
"""
import json
import os
import re
import textwrap

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "mri_enhance")
OUT = os.path.join(ROOT, "notebooks", "Team12_CUDA_MRI_Enhancement.ipynb")

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


def read(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read()


def inline(text):
    text = re.sub(r"^from \.[\w.]* import \([^)]*\)\n", "", text, flags=re.M)
    text = re.sub(r"^from \.[\w.]* import [^\n]*\n", "", text, flags=re.M)
    text = text.replace("@njit(cache=True)", "@njit")
    return text.strip() + "\n"


def module(name):
    code(inline(read(name)))


def sections(name):
    """Split a module at its '# ====' banner comments -> list of chunks."""
    text = inline(read(name))
    parts = re.split(r"(?m)^(?=# =+\n# [^\n]+\n# =+\n)", text)
    return [p.strip() + "\n" for p in parts if p.strip()]


def kernel(name):
    with open(os.path.join(SRC, "kernels", f"{name}.cu"), encoding="utf-8") as f:
        src = f.read()
    code(f"%%writefile cuda_kernels/{name}.cu\n" + src)


# =============================================================================
# 1. Cover
# =============================================================================
md("""
# Team 12 – CUDA-Accelerated MRI Image Enhancement Pipeline

### CUDA-Accelerated MRI Image Enhancement Pipeline Using Histogram Equalization, Gaussian Denoising, and Sobel Edge Detection

| | |
|---|---|
| **Institution** | Cairo University – Faculty of Engineering |
| **Course** | SBE 4030 – Applied Parallel Computing in Medical Fields |
| **Team** | **TEAM 12** |
| **Members** | Ahmed Salah Gioshi Elshenawy · Ahmed Wael Shenif Mahmoud · Ahmed Hashem Ahmed Saleh · Mohamed El Sayed Abdelaziz El Sayed · Abdullah Mohamed Khalifa Mansour |
| **Application** | Medical image processing – brain MRI enhancement |
| **Data** | IXI brain MRI dataset (T2-weighted), CC BY-SA 3.0 |

---

**How to run this notebook on Google Colab**

1. `Runtime → Change runtime type → Hardware accelerator: GPU` (any NVIDIA GPU, e.g. T4).
2. `Runtime → Run all`. The first cell installs **PyCUDA** (about 1–2 minutes); the whole notebook then takes a few minutes.
3. All benchmark tables (CSV), figures (PNG) and metadata are written to `results/`; the last cell zips them for download.

Every number, table and graph below is produced **by executing the code in this notebook** on the GPU it runs on. Nothing is typed in by hand.
""")

md("""
## Contents
1. Academic cover (above)
2. Project overview
3. Dataset
4. Mathematical foundations
5. Sequential CPU implementation
6. CUDA environment
7. CUDA implementation
8. Optimization techniques
9. Correctness validation
10. Visual results
11. Performance benchmarking
12. Performance graphs
13. Analysis
14. Conclusion
15. Team information
""")

# ---- setup
md("""
## 0. Setup

Installs PyCUDA when running on Colab (Numba, NumPy, SciPy, pandas, matplotlib, Pillow and nibabel are pre-installed on Colab).

The notebook uses **PyCUDA** (kernels compiled with NVCC) as the CUDA host driver, which is what the course statement suggests. If PyCUDA cannot be installed or NVCC is missing, it automatically falls back to **CuPy `RawModule`** (kernels compiled with NVRTC). CuPy is used **only** as a driver: it compiles, launches and copies. The CUDA C kernels are exactly the same in both cases, and no CuPy array operation is used for any algorithm.
""")
code(r'''
import os, sys, subprocess, importlib, warnings, time, json, platform
IN_COLAB = "google.colab" in sys.modules
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

def pip_install(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

# PyCUDA needs `nvcc` both to build and to compile kernels at run time. Colab ships the
# CUDA toolkit in /usr/local/cuda but does not always put it on PATH.
for cuda_home in ("/usr/local/cuda", "/usr/local/cuda-12", "/usr/local/cuda-12.8"):
    if os.path.exists(os.path.join(cuda_home, "bin", "nvcc")):
        os.environ["CUDA_HOME"] = cuda_home
        if os.path.join(cuda_home, "bin") not in os.environ["PATH"]:
            os.environ["PATH"] += os.pathsep + os.path.join(cuda_home, "bin")
        break

if IN_COLAB and importlib.util.find_spec("pycuda") is None:
    print("Installing PyCUDA (builds against Colab's CUDA toolkit, ~1-2 min) ...")
    pip_install("pycuda")
    importlib.invalidate_caches()
    if importlib.util.find_spec("pycuda") is None:
        print("PyCUDA could not be installed - the notebook will use the CuPy/NVRTC driver instead "
              "(same CUDA kernels).")
for mod, pkg in [("nibabel", "nibabel"), ("numba", "numba"), ("pandas", "pandas")]:
    if importlib.util.find_spec(mod) is None:
        pip_install(pkg)

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
import numba
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

WORK_DIR    = os.getcwd()
DATA_RAW    = os.path.join(WORK_DIR, "data", "raw")       # original NIfTI volumes (unchanged)
SAMPLE_DIR  = os.path.join(WORK_DIR, "data", "samples")   # extracted 8-bit slices + metadata
RESULTS_DIR = os.path.join(WORK_DIR, "results")           # CSV / JSON measurements
FIG_DIR     = os.path.join(RESULTS_DIR, "figures")         # PNG figures
for d in (DATA_RAW, SAMPLE_DIR, FIG_DIR, "cuda_kernels"):
    os.makedirs(d, exist_ok=True)
print("Python", platform.python_version(), "| NumPy", np.__version__, "| Numba", numba.__version__,
      "| pandas", pd.__version__, "| Colab:", IN_COLAB)
''')

md("""
### Project constants
Shared by the CPU and CUDA implementations: kernel weights, pipeline order, launch defaults, benchmark settings.
""")
module("config.py")

# =============================================================================
# 2. Overview
# =============================================================================
md(r"""
## 2. Project Overview

### Medical motivation
Brain MRI slices often have **low global contrast**: most voxels sit in a narrow band of grey levels and there is a large black background. They also carry **acquisition noise** (thermal, Rician). Radiologists and downstream algorithms (registration, segmentation, tumour detection) benefit from (a) stretched contrast, (b) reduced noise and (c) explicit edge or boundary information. Those three operations are applied to every slice of every volume. A single 3-D study has 100–200 slices, and a hospital PACS processes thousands of studies, so the operations must be **fast**.

### Problem statement
Every one of the three operations does a small, fixed amount of work **per pixel**, independently or with only a small neighbourhood. That is a textbook **data-parallel** workload. We implement the pipeline twice:

* a **sequential CPU** reference that visits one pixel at a time, and
* a **CUDA** implementation in which one GPU thread handles one pixel (or one histogram bin),

then verify that both produce **identical** images and measure how much faster the GPU is, and *why*.

### Objectives
1. Correct sequential implementations of histogram equalization, 5×5 Gaussian denoising and 3×3 Sobel edge detection.
2. Our own CUDA kernels for every stage, including parallel histogram (atomics), parallel prefix-sum, and stencil kernels.
3. Optimised variants: shared-memory privatised histogram, shared-memory tiled Gaussian, separable Gaussian, block-size tuning.
4. An integrated GPU pipeline that keeps all intermediates in device memory (one upload, one download).
5. Rigorous correctness testing and timing (CUDA events, medians, kernel-only vs end-to-end).
6. Evidence-based analysis of speed-up, scalability and bottlenecks.

### Proposed pipeline (default order, configurable)
```
  IXI T2 volume ──► axial slice ──► 8-bit image (H×W uint8)
                                          │   H2D copy (once)
          ┌───────────────────────────────▼───────────────────────────────┐
  GPU     │ 1. Histogram equalization                                      │
  device  │    histogram (atomics) → CDF (parallel scan) → LUT → mapping   │
  memory  │ 2. Gaussian 5×5 denoising  (global | shared tile | separable)  │
          │ 3. Sobel edge detection    (Gx, Gy, |G|, max-reduction, norm.) │
          └───────────────────────────────┬───────────────────────────────┘
                                          │   D2H copy (once)
                                   edge map / enhanced image
```
Every stage maps `uint8 → uint8`, so the order can be changed. Section 10 compares *HE → Gaussian* with *Gaussian → HE*, because equalization can amplify noise.
""")

# =============================================================================
# 3. Dataset
# =============================================================================
md(r"""
## 3. Dataset

**IXI dataset** (Information eXtraction from Images, Imperial College London): about 600 MR images of healthy subjects from three London hospitals (Guy's, Hammersmith, Institute of Psychiatry). It is distributed under **CC BY-SA 3.0**: <https://brain-development.org/ixi-dataset/>.

| Property | Value |
|---|---|
| Modality used | T2-weighted (`IXI-T2.tar`) |
| Format | NIfTI-1 (`.nii.gz`), one 3-D volume per subject |
| Volume size | 256 × 256 × 112–130 axial slices, voxel ≈ 0.9 × 0.9 × 1.2 mm |
| Stored type | `int16` |

**Download strategy (no unnecessary data).** The official archive is a single 3.6 GiB tar file. We **stream** it over HTTPS with Python's `tarfile` in sequential mode and stop after the first `N_SUBJECTS` volumes (about 6–7 MB each), so only about 20 MB is transferred. The original volumes are saved unchanged in `data/raw/`.

**Preprocessing (reproducible, `to_uint8`)**
1. Select one axial slice at 55 % of the volume height (shows the lateral ventricles).
2. Rotate by 90° for the usual display orientation (anterior up).
3. Map intensities linearly from [0, p99.5] to [0, 255], clipping the 0.5 % brightest voxels (hot spots).
4. Round to `uint8`, giving a 256 × 256 8-bit grayscale image with 256 intensity levels.

**Scalability workloads.** For timing at 512² … 4096², the 256² slice is resampled with bicubic interpolation. This only changes the **amount of work**. It does not add anatomical detail, and the resampled images are never presented as higher-resolution scans.

If the download is not possible, set `USE_UPLOADED_IMAGES = True` and upload your own MRI slices (PNG/JPG or NIfTI).
""")
for chunk in sections("data.py"):
    code(chunk)
code(r'''
USE_UPLOADED_IMAGES = False   # True -> use your own MRI files instead of IXI
N_SUBJECTS = 3                # number of IXI volumes to stream (~6-7 MB each)

def get_uploaded_images():
    """Colab: file-upload dialog. Elsewhere: every file in data/user/."""
    if IN_COLAB:
        from google.colab import files
        paths = list(files.upload().keys())
    else:
        user_dir = os.path.join(WORK_DIR, "data", "user")
        os.makedirs(user_dir, exist_ok=True)
        paths = [os.path.join(user_dir, f) for f in sorted(os.listdir(user_dir))]
    return [(os.path.basename(p), load_user_image(p), {"source_file": os.path.basename(p)})
            for p in paths]

samples = []
if not USE_UPLOADED_IMAGES:
    try:
        t0 = time.time()
        samples = prepare_ixi_samples(DATA_RAW, SAMPLE_DIR, N_SUBJECTS, modality="T2")
        DATA_SOURCE = "IXI T2 (streamed subset)"
        print(f"IXI subset ready in {time.time() - t0:.1f} s:",
              ", ".join(os.path.basename(p) for p in sorted(os.listdir(DATA_RAW))))
    except Exception as exc:
        print("IXI download failed:", exc, "-> falling back to uploaded images")
if not samples:
    samples = get_uploaded_images()
    DATA_SOURCE = "user-uploaded images"
assert samples, "No MRI images available - upload at least one image."

BASE_NAME, BASE_IMG, BASE_META = samples[0]      # slice used for the benchmarks
dataset_table = pd.DataFrame([{"slice": n, **{k: m.get(k) for k in
    ["source_file", "volume_shape", "volume_dtype", "voxel_size_mm", "slice_index",
     "raw_min", "raw_max", "scale_high", "slice_shape", "slice_dtype"]}} for n, _, m in samples])
display(dataset_table)
''')
code(r'''
fig, axes = plt.subplots(1, len(samples), figsize=(4.2 * len(samples), 4.4))
for ax, (name, img, meta) in zip(np.atleast_1d(axes), samples):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{name}\n{img.shape[0]}x{img.shape[1]} {img.dtype}, range {img.min()}-{img.max()}", fontsize=9)
    ax.axis("off")
plt.suptitle(f"Input MRI slices ({DATA_SOURCE})", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()
''')

# =============================================================================
# 4. Mathematics
# =============================================================================
md(r"""
## 4. Mathematical Foundations

All images are 8-bit: $I(x,y) \in \{0,\dots,255\}$, width $W$, height $H$, $N = W H$ pixels. Pixel $(x,y)$ (column $x$, row $y$) is stored **row-major** at index $y\,W + x$.

### 4.1 Histogram and histogram equalization (HE)
$$h(v) = \#\{(x,y) : I(x,y) = v\},\qquad \sum_{v=0}^{255} h(v) = N$$
$$\mathrm{cdf}(v) = \sum_{u=0}^{v} h(u)\qquad\text{(inclusive prefix sum)}$$
$$\mathrm{lut}(v) = \operatorname{round}\!\left(\frac{\mathrm{cdf}(v)-\mathrm{cdf}_{\min}}{N-\mathrm{cdf}_{\min}}\cdot 255\right),\qquad I'(x,y)=\mathrm{lut}\big(I(x,y)\big)$$
$\mathrm{cdf}_{\min}$ is the CDF of the darkest grey level present, so that level maps to 0 and the brightest maps to 255. The mapping is monotone, so it re-distributes grey levels to make the output histogram approximately uniform and the contrast stronger. We use exact **integer** arithmetic: $\big((\mathrm{cdf}-\mathrm{cdf}_{\min})\cdot255 + \lfloor d/2\rfloor\big) \,//\, d$ with $d = N-\mathrm{cdf}_{\min}$. **Edge case:** for a constant image $d = 0$, and we use the identity mapping because there is no contrast to stretch.

### 4.2 Gaussian denoising (5×5)
The binomial row $g = [1,4,6,4,1]/16$ is the discrete Gaussian with variance $n/4 = 1$ (so $\sigma = 1$ pixel). The 2-D kernel is the outer product
$$G = g^\top g = \frac{1}{256}\begin{bmatrix}1&4&6&4&1\\4&16&24&16&4\\6&24&36&24&6\\4&16&24&16&4\\1&4&6&4&1\end{bmatrix},\qquad \textstyle\sum G = 1 \;\text{(normalised)}$$
$$I_G(x,y) = \Big\lfloor \tfrac{1}{256}\Big(\textstyle\sum_{i=-2}^{2}\sum_{j=-2}^{2} 256\,G_{ij}\, I\big(c_x(x+j),\, c_y(y+i)\big) + 128\Big)\Big\rfloor$$
with **clamp-to-edge** boundary handling $c_x(t)=\min(\max(t,0),W-1)$ (border pixels are replicated). Integer weights make every implementation bit-identical.
**Separability:** $G * I = g^\top * (g * I)$, a horizontal 1-D pass then a vertical one. The work per pixel drops from 25 to 5 + 5 = 10 multiply-adds, at the cost of an intermediate image. The intermediate keeps un-normalised sums ≤ 255·16 = 4080 in `uint16`, so it is still exact.

### 4.3 Sobel edge detection
$$S_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix},\quad S_y=\begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix},\quad G_x = S_x \star I,\; G_y = S_y \star I$$
$$|G| = \sqrt{G_x^2+G_y^2},\qquad E(x,y)=\operatorname{round}\!\Big(255\cdot\frac{|G|(x,y)}{\max |G|}\Big)$$
$G_x$ and $G_y$ are exact integers in $[-1020, 1020]$. $|G|^2 \le 2\cdot1020^2$ fits in 32 bits. The normalisation needs a **global maximum**, which is a reduction over all pixels. The boundary is clamp-to-edge. A flat image has $\max|G|=0$, so its output is all zeros.

### 4.4 Work per pixel
| Operation | Sequential cost | Parallel pattern |
|---|---|---|
| Histogram | $O(N)$ | scatter with atomics (contention!) |
| CDF | $O(256)$ | parallel prefix sum, $\log_2 256 = 8$ steps |
| LUT mapping | $O(N)$ | map (embarrassingly parallel) |
| Gaussian direct | $25N$ MAC | stencil (map with overlapping reads) |
| Gaussian separable | $10N$ MAC | two stencils + intermediate |
| Sobel | $\approx 12N$ ops + max | stencil + reduction |
""")

# =============================================================================
# 5. CPU implementation
# =============================================================================
md(r"""
## 5. Sequential CPU Implementation

**Methodology.** Each algorithm is written as explicit nested `for` loops over rows and columns, one pixel at a time, the same way it would be written in C. To make the sequential baseline **fair** (interpreted Python loops would be about 100× slower and exaggerate the GPU speed-up), the loops are compiled to native machine code with **Numba `@njit`**:
* single-threaded (no `parallel=True`, no `prange`): a true sequential algorithm,
* no `fastmath`: IEEE semantics, identical to the GPU arithmetic.

The CPU code serves as both the **correctness reference** and the **performance baseline**.
""")
cpu_chunks = sections("cpu_reference.py")
cpu_titles = {
    1: "**Input validation.** Rejects empty, non-2-D or non-`uint8` inputs.",
    2: "**Histogram.** One pass over all pixels, `hist[v] += 1`.",
    3: "**Histogram equalization.** Running-sum CDF, `cdf_min`, exact integer LUT, mapping pass.",
    4: "**Gaussian 5×5.** Direct (25 MAC/px) and separable (2 passes, 10 MAC/px) versions with clamp-to-edge borders.",
    5: "**Sobel.** Integer gradients, squared magnitude, running maximum, then float32 normalisation.",
    6: "**Complete sequential pipeline.** Stages applied in a configurable order.",
}
for i, ch in enumerate(cpu_chunks):
    if i in cpu_titles:
        md(cpu_titles[i])
    code(ch)
code(r'''
# Compile once (JIT), then time each sequential stage on the real MRI slice.
warmup_cpu()
def t_ms(fn, *a, reps=5):
    best = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = fn(*a); best.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(best)), out

rows = []
for name, fn in [("histogram", cpu_histogram), ("histogram equalization", cpu_histogram_equalization),
                 ("gaussian 5x5 (direct)", cpu_gaussian5x5), ("gaussian (separable)", cpu_gaussian_separable),
                 ("sobel", cpu_sobel), ("full pipeline", lambda im: run_cpu_pipeline(im)["final"])]:
    ms, _ = t_ms(fn, BASE_IMG)
    rows.append({"CPU stage": name, "image": f"{BASE_IMG.shape[0]}x{BASE_IMG.shape[1]}", "median time (ms)": round(ms, 4)})
display(pd.DataFrame(rows))
cpu_outputs = run_cpu_pipeline(BASE_IMG)
print("Histogram sums to pixel count:", int(cpu_histogram(BASE_IMG).sum()) == BASE_IMG.size)
''')

# =============================================================================
# 6. CUDA environment
# =============================================================================
md(r"""
## 6. CUDA Environment

The next cell defines the host-side driver layer (`PyCudaBackend` / `CupyBackend`): compiling `.cu` source, allocating device memory, `memcpy` H2D/D2H, launching with an explicit grid/block/shared-memory configuration, and CUDA events. `get_backend()` compiles and runs a 3-line self-test kernel before it is used.

> **If this section fails:** the runtime has no GPU. On Colab choose `Runtime → Change runtime type → GPU` and re-run all cells.
""")
module("gpu_backend.py")
code(r'''
KERNEL_DIR = os.path.join(WORK_DIR, "cuda_kernels")   # where Section 7 writes the .cu files
be = get_backend()            # PyCUDA on Colab (fallback: CuPy/NVRTC)
info = be.device_info()
display(pd.DataFrame(list(info.items()), columns=["property", "value"]))
try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
except Exception as exc:
    print("nvidia-smi not available:", exc)
''')

# =============================================================================
# 7. CUDA implementation
# =============================================================================
md(r"""
## 7. CUDA Implementation

### 7.1 Programming model used
* **Kernel** = a C function executed by many threads (`__global__`). The host launches it with `<<<grid, block, sharedBytes>>>`. PyCUDA's `fn(..., grid=, block=, shared=)` is the same thing.
* **Thread hierarchy:** grid → blocks → warps of 32 threads → threads. Image kernels use **2-D** blocks and grids so that the thread index maps directly to pixel coordinates:
```
x = blockIdx.x * blockDim.x + threadIdx.x     // column
y = blockIdx.y * blockDim.y + threadIdx.y     // row
grid = ( ceil(W / blockDim.x), ceil(H / blockDim.y) )
if (x >= W || y >= H) return;                 // guard: last blocks overhang the image
```
  Example: a 2048 × 2048 image with 16 × 16 blocks gives a 128 × 128 grid of 16 384 blocks and 4 194 304 threads, one per pixel. Flattened 1-D kernels (histogram, LUT mapping, Sobel normalisation) use `i = blockIdx.x * blockDim.x + threadIdx.x` with 256-thread blocks.
* **Memory model used**

| Memory | Scope / speed | Used for |
|---|---|---|
| Global (device DRAM) | all threads, ~hundreds of cycles, cached in L2/L1 | images, histogram, LUT, intermediates |
| Shared (on-chip, per block) | block only, ~register speed | private histograms, CDF scan buffers, Gaussian tiles, LUT copy, reduction partials |
| Constant (cached, broadcast) | read-only, all threads | Gaussian weights (every thread reads the same weight at the same time → broadcast) |
| Registers | per thread | accumulators, gradients |

* **Synchronisation:** `__syncthreads()` (block barrier) between phases that communicate through shared memory; **atomics** (`atomicAdd`, `atomicMax`) for many-writer updates; kernels on the same stream run in order, so no host synchronisation is needed between pipeline stages.
* **Host ↔ device transfers:** the pipeline uploads the slice **once**, runs all six kernel launches (default: shared-memory Gaussian) on device-resident buffers, and downloads **once**.

The CUDA C sources are written to `cuda_kernels/*.cu` by the next cells and then compiled at run time.
""")
md(r"""
### 7.2 Kernel file 1: parallel histogram
* `histogram_global_atomic`: grid = ⌈N/256⌉ blocks × 256 threads, one thread per pixel, one global `atomicAdd` each. Simple, but every pixel of the same intensity serialises on the same memory address.
* `histogram_shared_privatized`: each block keeps a **private 256-bin histogram in shared memory** (1 KiB). Threads loop over the image with a **grid-stride loop** (thread coarsening), increment fast on-chip counters, and after `__syncthreads()` merge with ≤ 256 global atomics per block. The grid is capped at one full wave of resident blocks (#SMs × 1536/256).
""")
kernel("histogram")
md(r"""
### 7.3 Kernel file 2: CDF (parallel prefix sum), LUT and mapping
* `equalization_build_lut`: **one block of 256 threads**, one per bin. Hillis–Steele inclusive scan in shared memory: 8 steps, each step `v[t] += v[t - 2^k]`, **double-buffered** so that a thread never overwrites a value another thread still reads in the same step, with `__syncthreads()` after every step. Then the thread whose bin is the first non-empty one publishes `cdf_min` (a race-free single writer), and every thread computes its LUT entry with 64-bit integer arithmetic.
* `apply_lut`: ⌈N/256⌉ × 256 threads. Each block first copies the 256-byte LUT into **shared memory**. Constant memory would serialise here because neighbouring threads look up different entries. Then `out[i] = lut[in[i]]` with coalesced reads and writes.
""")
kernel("equalization")
md(r"""
### 7.4 Kernel file 3: Gaussian 5×5 (three implementations)
* `gaussian5x5_global` (**baseline**): 2-D grid, one thread per pixel, 25 global-memory reads (served largely by L1/L2), weights in `__constant__` memory.
* `gaussian5x5_shared` (**tiled**): the block cooperatively loads a `(Bx+4) × (By+4)` tile (output region plus a 2-pixel halo, borders clamped) into **dynamic shared memory**, then `__syncthreads()`, then 25 shared-memory reads per output. Each input byte is fetched from global memory about once per block instead of up to 25 times. Shared memory per block for a 16×16 block is 20×20 = 400 B.
* `gaussian_row_pass` + `gaussian_col_pass` (**separable**): 5 + 5 reads and multiply-adds per pixel, a `uint16` intermediate of W·H·2 bytes, two launches.
""")
kernel("gaussian")
md(r"""
### 7.5 Kernel file 4: Sobel with a fused max-reduction
* `sobel_magnitude`: 2-D grid. Each thread computes integer $G_x, G_y$ from its clamped 3×3 neighbourhood, stores $|G|^2$ (`uint32`), and joins a **two-level reduction** for the image maximum: warp-level `__shfl_down_sync` (registers only), then per-warp results in shared memory, warp 0 reduces them, and **one `atomicMax` per block** goes to global memory. There is no early `return`, because every thread must take part in the shuffles and the barrier.
* `sobel_normalize`: 1-D grid. Reads the maximum directly from device memory (no host round-trip) and writes $E = \mathrm{round}(255\,|G|/\max|G|)$ in IEEE float32, in the same operation order as the CPU.
""")
kernel("sobel")
md(r"""
### 7.6 Host code: memory management, launch configuration, pipeline
`CudaEnhancer` compiles the four files once, then:
* `DeviceBuffers` allocates all device memory for one image size **once** (stage images, `uint16` tmp, `uint32` |G|², histogram/CDF/LUT, max), so allocation is never inside the timed loop.
* `*_dev` methods choose grid/block/shared memory and enqueue kernels without any host synchronisation.
* `run_pipeline` records CUDA events around H2D, each stage, and D2H.
""")
module("cuda_pipeline.py")
code(r'''
enh = CudaEnhancer(be)
print("Backend:", info["backend"], "| GPU:", info["gpu_name"], "| compiler:", info["compiler"])
for (h, w) in [BASE_IMG.shape, (2048, 2048)]:
    display(Markdown(f"**Launch configuration for a {w} x {h} image (block 16x16 for 2-D kernels, 256 for 1-D):**"))
    display(pd.DataFrame(enh.launch_plan(w, h)))
bufs = enh.buffers(2048, 2048)
print(f"Device memory for one 2048x2048 pipeline: {bufs.nbytes / 2**20:.1f} MiB")
''')
code(r'''
# First complete GPU run on the real slice: one upload, 6 kernel launches (+2 memsets), one download.
gpu_outputs, gpu_t = enh.run_pipeline(BASE_IMG)
display(pd.DataFrame([gpu_t]).round(4))
print("GPU final output identical to CPU:", np.array_equal(gpu_outputs["final"], cpu_outputs["final"]))
''')

# =============================================================================
# 8. Optimization
# =============================================================================
md(r"""
## 8. CUDA Optimization Techniques

| Optimisation | Kernel | Idea | What we measure (Sec. 11–12) |
|---|---|---|---|
| Shared-memory **privatisation** | `histogram_shared_privatized` | turn N contended global atomics into on-chip atomics + ≤256 global merges per block | global vs privatised histogram, on images with 1, ~100 and 256 occupied bins (contention) |
| **Parallel prefix sum** | `equalization_build_lut` | $O(\log n)$ step scan instead of a sequential running sum | correctness (CDF identical) |
| Shared-memory **tiling** with halo | `gaussian5x5_shared` | load each input byte once per block, reuse it 25× from on-chip memory | global vs shared vs separable across sizes |
| **Separable** convolution | `gaussian_row_pass/col_pass` | 10 instead of 25 MAC and loads per pixel | same |
| **Coalescing** | all kernels | `threadIdx.x` ↔ consecutive columns → a warp reads one contiguous row segment | block-shape sweep (8×8 vs 32×8) |
| **Block-size tuning / occupancy** | 2-D kernels | warps per block vs resident blocks per SM vs registers/shared memory | 8×8, 16×16, 32×8, 32×32 sweep + theoretical occupancy |
| **Warp-level reduction** | `sobel_magnitude` | `__shfl_down_sync` + 1 atomic per block instead of per pixel | correctness, Sobel time |
| **Kernel fusion** | `sobel_magnitude` | gradient + max in one pass (no extra read of the image) | – |
| **Device-resident pipeline** | `run_pipeline` | intermediates never leave the GPU: 2 transfers instead of 6 | kernel vs end-to-end breakdown |
| **Pinned host memory** | transfers | page-locked buffers allow direct DMA | pageable vs pinned bandwidth |

**Shared-memory tile layout (16×16 block, 5×5 filter → 2-pixel halo):**
```
          ◄──────────── 20 bytes ────────────►
        ┌──┬──────────────────────────────┬──┐ ▲
        │  │       top halo (2 rows)      │  │ │
        ├──┼──────────────────────────────┼──┤ │
        │ 2│                              │2 │ │
        │co│   16 × 16 outputs            │co│ 20 rows   = 400 B shared memory
        │ls│   (thread (tx,ty) computes   │ls│ │           256 outputs reuse 400 loads
        │  │    output (tx,ty) from       │  │ │           (vs 256 × 25 = 6400 reads)
        │  │    tile[ty..ty+4][tx..tx+4]) │  │ │
        ├──┼──────────────────────────────┼──┤ │
        │  │     bottom halo (2 rows)     │  │ │
        └──┴──────────────────────────────┴──┘ ▼
```
Loading uses a block-strided loop over the linearised tile, so consecutive threads load consecutive bytes of a tile row (coalesced), and it covers the halo for any block shape. **Theoretical occupancy** for each configuration (from the registers and shared memory reported by the compiler):
""")
code(r'''
res = enh.kernel_resources()
occ_rows = []
for k, dyn in [("gaussian5x5_global", None), ("gaussian5x5_shared", "tile"), ("gaussian_row_pass", None),
               ("gaussian_col_pass", None), ("sobel_magnitude", None)]:
    for b in BLOCK_CONFIGS:
        smem = (res[k]["shared_size_bytes"] or 0) + ((b[0] + 4) * (b[1] + 4) if dyn else 0)
        occ, nb, lim = theoretical_occupancy(info, b[0] * b[1], res[k]["num_regs"], smem)
        occ_rows.append({"kernel": k, "block": f"{b[0]}x{b[1]}", "threads": b[0] * b[1],
                         "regs/thread": res[k]["num_regs"], "smem/block (B)": smem,
                         "resident blocks/SM": nb, "occupancy": round(occ, 2), "limited by": lim})
display(pd.DataFrame(occ_rows))
''')

# =============================================================================
# 9. Correctness
# =============================================================================
md(r"""
## 9. Correctness Validation

Strategy:
1. The CPU reference itself was checked against **independent** NumPy/SciPy implementations (`np.bincount`, `np.cumsum`, `scipy.ndimage.correlate(mode="nearest")`) in the repository's test suite (`tests/test_cpu_reference.py`).
2. Every CUDA kernel, variant and block shape is compared with the CPU reference on the real MRI slices **and** on edge cases: 1×1, tiny, non-square, sizes not divisible by the block, constant images, low/high contrast, a noisy phantom, a sharp step, and a 1024² random image.

**Tolerance.** All arithmetic is integer, except the Sobel normalisation, which uses identical IEEE float32 operations. The expected result is therefore **exact equality** (max |error| = 0), and that is what we test. Metrics reported: max absolute error, mean absolute error, RMSE, PSNR (∞ when identical).
""")
module("metrics.py")
module("validation.py")
module("plots.py")
code(r'''
val_images = {f"IXI {n}": im for n, im, _ in samples}
val_images.update(edge_case_images())
validation = validate_all(enh, val_images)
validation.to_csv(os.path.join(RESULTS_DIR, "correctness.csv"), index=False)
display(validation)
print(f"{int(validation['comparisons'].sum())} CPU-vs-GPU comparisons, "
      f"all exact: {bool(validation['all_exact'].all())}, worst max|error| = {validation['max_abs_error'].max():.0f}")
''')
code(r'''
p = fig_cpu_gpu_difference(cpu_outputs["final"], gpu_outputs["final"],
                           os.path.join(FIG_DIR, "cpu_vs_gpu_difference.png"), "final edge map")
display(Image(p, width=900))
''')

# =============================================================================
# 10. Visual results
# =============================================================================
md(r"""
## 10. Visual Results

For each slice: (1) original, (2) its histogram, (3) histogram-equalized image, (4) Gaussian-denoised image, (5) Sobel edge map, (6) final pipeline output (HE → Gaussian → Sobel), plus the "enhanced" intermediate (HE → Gaussian) and the histogram after equalization. All images shown come from the **GPU** run (verified identical to the CPU above).
""")
code(r'''
for name, img, _ in samples:
    g_outs, _ = enh.run_pipeline(img)
    p = fig_visual_results(img, g_outs["equalize"], enh.gaussian(img), enh.sobel(img),
                           g_outs["gaussian"], g_outs["final"],
                           os.path.join(FIG_DIR, f"visual_{name}.png"), title=f"GPU pipeline on {name}")
    display(Image(p, width=1100))
''')
md(r"""
### 10.1 Does the order of the stages matter? (noise amplification)
Histogram equalization stretches the grey levels that occur most often. In an MRI slice these include the **dark background**, whose low-level noise is spread over many grey levels. HE therefore makes background noise **more visible**, and Sobel then reports that noise as "edges". Smoothing **first** (Gaussian → HE) removes some noise before it is amplified, but the HE then re-stretches whatever noise remains, *after* the smoothing. We measure both orders on every slice:
* **background std**: residual variation in the air region of the enhanced image (lower = cleaner),
* **tissue / background edge ratio**: mean Sobel response on tissue divided by that on background (higher = edges concentrated on anatomy).

This is a quantitative comparison for these slices, not a claim that one order is universally optimal.
""")
code(r'''
ALT_ORDER = ("gaussian", "equalize", "sobel")
order_rows = []
for name, img, _ in samples:
    a, _ = enh.run_pipeline(img, DEFAULT_ORDER)
    b, _ = enh.run_pipeline(img, ALT_ORDER)
    for r in order_effect_table(img, {"HE > Gaussian > Sobel": a, "Gaussian > HE > Sobel": b}):
        order_rows.append({"slice": name, **r})
order_effect = pd.DataFrame(order_rows)
order_effect.to_csv(os.path.join(RESULTS_DIR, "order_effect.csv"), index=False)
display(order_effect.round(3))
display(pd.DataFrame([{"image": "original", **contrast_stats(BASE_IMG)},
                      {"image": "equalized", **contrast_stats(cpu_outputs["equalize"])}]).round(3))
p = fig_order_comparison(BASE_IMG, enh.run_pipeline(BASE_IMG, DEFAULT_ORDER)[0],
                         enh.run_pipeline(BASE_IMG, ALT_ORDER)[0],
                         "HE > Gaussian > Sobel", "Gaussian > HE > Sobel",
                         os.path.join(FIG_DIR, "order_comparison.png"))
display(Image(p, width=950))
''')

# =============================================================================
# 11. Benchmarking
# =============================================================================
md(r"""
## 11. Performance Benchmarking

### Methodology
| Item | Choice |
|---|---|
| CPU timing | `time.perf_counter()` around one call of the compiled single-thread Numba function. JIT compilation is triggered before timing. |
| GPU kernel timing | **CUDA events** recorded on the GPU stream immediately before and after the launch(es). The time is measured by the GPU: no Python overhead, **no transfers**. |
| GPU end-to-end | CUDA events around **H2D + all kernels + D2H**, plus host wall-clock time. |
| Warm-up | at least 3 runs **and** at least 150 ms of the same work before timing, so the GPU leaves its idle clock state. Compilation and allocation are never timed. |
| Repetitions | GPU 50, CPU 7 (3 for 4096²). We report the **median** plus mean, std and min. |
| Variability | Sub-millisecond GPU timings vary between runs, especially on a GPU that also drives a desktop display or is shared (Colab). Differences smaller than about 10 % at ≤ 512² are treated as noise. |
| Sizes | 256² (native) … 4096² (bicubic resamples of the same slice) |
| Check | every timed GPU result is compared with the CPU output (`matches_cpu`) |

**Speed-up** = CPU time / GPU time. **Throughput** = pixels / time. **Effective bandwidth** = minimum bytes the kernel must move / kernel time.

*Note on fairness:* the CPU baseline is **single-threaded** compiled code, as the project requires a *sequential* implementation. A multi-core CPU implementation would be faster by at most its core count.
""")
module("benchmark.py")
code(r'''
SIZES = [256, 512, 1024, 2048, 4096]     # reduce if the runtime is slow
bench_images = {s: resize_uint8(BASE_IMG, s) for s in SIZES}
HW = f"{info['gpu_name']} vs {info['cpu_name']} (1 thread)."
print("Benchmark sizes:", SIZES, "| base slice:", BASE_NAME)
''')
md("### 11.1 Per-operation timing (CPU sequential vs CUDA kernels)")
code(r'''
ops = bench_operations(enh, bench_images)
ops.to_csv(os.path.join(RESULTS_DIR, "operations.csv"), index=False)
display(ops[["size", "operation", "implementation", "median_ms", "std_ms", "throughput_mpix_s",
             "effective_bw_gbs", "matches_cpu"]].round(4))
''')
md("### 11.2 Complete pipeline: CPU vs GPU kernels vs GPU end-to-end")
code(r'''
pipe = bench_pipeline(enh, bench_images)
pipe.to_csv(os.path.join(RESULTS_DIR, "pipeline.csv"), index=False)
cols = ["size", "cpu_ms", "gpu_h2d_ms", "gpu_equalize_ms", "gpu_gaussian_ms", "gpu_sobel_ms",
        "gpu_kernels_ms", "gpu_d2h_ms", "gpu_gpu_total_ms", "gpu_wall_ms", "speedup_kernels",
        "speedup_end_to_end", "transfer_fraction", "gpu_e2e_throughput_mpix_s", "matches_cpu"]
display(pipe[cols].round(4))
''')
md("### 11.3 Optimisation comparison: Gaussian variant inside the full pipeline (largest size)")
code(r'''
pv = []
for gvar in GAUSSIAN_VARIANTS:
    r = bench_pipeline(enh, {SIZES[-1]: bench_images[SIZES[-1]]}, gaussian_variant=gvar,
                       progress=lambda *a: None)
    r.insert(0, "gaussian_variant", gvar)
    pv.append(r)
pipe_variants = pd.concat(pv, ignore_index=True)
pipe_variants.to_csv(os.path.join(RESULTS_DIR, "pipeline_gaussian_variants.csv"), index=False)
display(pipe_variants[["gaussian_variant", "size", "cpu_ms", "gpu_gaussian_ms", "gpu_kernels_ms",
                       "gpu_gpu_total_ms", "speedup_kernels", "speedup_end_to_end"]].round(4))
''')
md("### 11.4 Block-configuration tuning (2048 × 2048)")
code(r'''
BLOCK_SIZE_IMG = 2048 if 2048 in bench_images else SIZES[-1]
blocks = bench_block_sizes(enh, bench_images[BLOCK_SIZE_IMG])
blocks.to_csv(os.path.join(RESULTS_DIR, "block_sizes.csv"), index=False)
display(blocks[["kernel", "block", "grid", "total_blocks", "threads_per_block", "median_ms", "std_ms",
                "registers_per_thread", "shared_bytes_per_block", "theoretical_occupancy",
                "occupancy_limiter", "matches_cpu"]].round(4))
''')
md("### 11.5 Histogram: atomic contention (global atomics vs shared-memory privatisation)")
code(r'''
hc = bench_histogram_contention(enh, bench_images[BLOCK_SIZE_IMG])
hc.to_csv(os.path.join(RESULTS_DIR, "histogram_contention.csv"), index=False)
display(hc.round(4))
''')
md("### 11.6 Host ↔ device transfers (pageable vs pinned host memory)")
code(r'''
tr = bench_transfers(enh, bench_images)
tr.to_csv(os.path.join(RESULTS_DIR, "transfers.csv"), index=False)
display(tr.round(4))
with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
    json.dump({"device": info, "kernel_resources": enh.kernel_resources(), "sizes": SIZES,
               "base_image": BASE_NAME, "data_source": DATA_SOURCE,
               "cpu_repeats": CPU_REPEATS, "gpu_repeats": GPU_REPEATS, "warmup": WARMUP,
               "statistic": "median", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
              f, indent=2, default=str)
print("All measurements saved to", RESULTS_DIR)
''')

# =============================================================================
# 12. Graphs
# =============================================================================
md("""
## 12. Performance Graphs
All graphs are generated from the DataFrames measured in Section 11 (also saved as CSV in `results/`).
""")
code(r'''
figs = [
    fig_pipeline_time(pipe, os.path.join(FIG_DIR, "fig1_cpu_vs_gpu_time.png"), HW),
    fig_speedup(pipe, os.path.join(FIG_DIR, "fig2_speedup.png"), HW),
    fig_gaussian_variants(ops, os.path.join(FIG_DIR, "fig3_gaussian_variants.png"), HW),
    fig_gaussian_relative(ops, os.path.join(FIG_DIR, "fig3b_gaussian_relative.png"), SIZES[-1]),
    fig_block_sizes(blocks, os.path.join(FIG_DIR, "fig4_block_sizes.png")),
    fig_time_breakdown(pipe, os.path.join(FIG_DIR, "fig5_kernel_vs_transfer.png")),
    fig_throughput(pipe, os.path.join(FIG_DIR, "fig6_throughput.png"), HW),
    fig_operation_speedups(ops, os.path.join(FIG_DIR, "fig7_operation_speedups.png"), HW),
    fig_histogram_contention(hc, os.path.join(FIG_DIR, "fig8_histogram_contention.png")),
    fig_transfers(tr, os.path.join(FIG_DIR, "fig9_transfers.png")),
]
for p in figs:
    display(Image(p, width=820))
''')

# =============================================================================
# 13. Analysis
# =============================================================================
md("""
## 13. Analysis

### 13.1 Findings computed from *this* run
The following statements are generated from the tables above, so they always describe the GPU this notebook was executed on.
""")
code(r'''
findings = key_findings(ops, pipe, blocks, hc, tr, info)
with open(os.path.join(RESULTS_DIR, "findings.txt"), "w") as f:
    f.write("\n".join(findings))
display(Markdown("\n".join(f"* {s}" for s in findings)))
''')

md("""
### 13.2 Discussion
The explanation of each effect is fixed, but every number and every "faster/slower" verdict below is computed from this run's measurements by `discussion_markdown()`. If an optimisation did not help on this GPU, the text says so.
""")
module("analysis.py")
code(r'''
discussion = discussion_markdown(ops, pipe, blocks, hc, tr, info)
with open(os.path.join(RESULTS_DIR, "discussion.md"), "w", encoding="utf-8") as f:
    f.write(discussion)
display(Markdown(discussion))
''')

md(r"""
### 13.3 Course concepts → where they are demonstrated
| Course concept | Implementation (file / kernel) | Experiment / evidence |
|---|---|---|
| Sequential vs parallel | `cpu_reference.py` (Numba, 1 thread) vs `kernels/*.cu` | Sec. 11.1–11.2, Fig. 1–2, 7 |
| CUDA programming model | `__global__` kernels, `CudaEnhancer.*_dev` launches | launch-plan table, Sec. 7.6 |
| 2-D indexing | `x = blockIdx.x*blockDim.x+threadIdx.x` in `gaussian.cu`, `sobel.cu` | non-square / non-multiple sizes exact (Sec. 9) |
| Global memory | `gaussian5x5_global`, `histogram_global_atomic` | baselines in Fig. 3, 8 |
| Shared memory | `gaussian5x5_shared` tile, privatised histogram, scan buffers, LUT copy | Fig. 3, 8 |
| Constant memory | `c_gauss2d`, `c_gauss1d` (broadcast weights) | – |
| Synchronisation | `__syncthreads()` after tile load / scan step / histogram init and merge; atomics | exact results, determinism test |
| Memory locality and reuse | 5×5 neighbourhood reuse (tile vs L1 cache) | shared vs global analysis (13.2) |
| Coalescing | `threadIdx.x` → consecutive columns; linearised tile load | 8×8 vs 32×8 block sweep (Fig. 4) |
| Warps / SIMT | warp-shuffle max reduction in `sobel_magnitude`; whole-warp block sizes | Sobel kernel, block-size guard |
| Occupancy | registers + shared memory → resident blocks/SM | occupancy table (Sec. 8), Fig. 4 |
| Thread granularity / coarsening | 1 thread/pixel (stencils) vs grid-stride loop (histogram) | Fig. 8 |
| Parallel patterns | scatter + atomics, prefix sum, map, stencil, reduction | one kernel each |
| Performance analysis | CUDA events, medians, effective bandwidth | Sec. 11, findings 13.1 |
| Scalability | 256² → 4096² | Fig. 1, 2, 6 |
| Bottleneck analysis | kernel vs transfer breakdown, pinned memory, L2 capacity | Fig. 5, 9 |
""")

# =============================================================================
# 14. Conclusion
# =============================================================================
md(r"""
## 14. Conclusion

* We implemented a complete **MRI enhancement pipeline** (histogram equalization, 5×5 Gaussian denoising, Sobel edges) **twice**: as a sequential CPU reference and as **ten of our own CUDA kernels**. The GPU and CPU results are **bit-identical** on real IXI brain MRI slices and on every edge case tested.
* The **parallel patterns** covered are scatter with atomics, parallel prefix sum, map, stencil and reduction. The **memory spaces** used are global, shared, constant and registers. Synchronisation uses barriers, atomics and warp shuffles.
* **Performance:** the speed-up grows with the image size until the GPU is saturated, and is far larger for kernel time than end-to-end. For large images **data movement, not computation, is the bottleneck**, so keeping the whole pipeline on the device is the most important design decision. The cell below prints the measured values for this run.
* **Optimisations are architecture-dependent.** Shared-memory privatisation gave the largest win (atomic contention). Whether shared-memory tiling of the Gaussian beats the cached global-memory version depends on the GPU's caches (the verdict for this run is in Section 13.2), while the separable algorithm, which needs fewer loads per pixel, wins at large sizes. Measuring, rather than assuming, was essential.
* **Medical observation:** equalization makes MRI anatomy more visible but also amplifies background noise. The order of denoising and equalization measurably changes the edge map (Sec. 10.1).

**Limitations and future work:** 2-D slices only (whole volumes could use `gridDim.z` or CUDA streams to overlap transfers); global HE only (CLAHE is better suited to MRI); the CPU baseline is single-threaded by design; timings on a shared Colab GPU can vary between sessions.
""")
code(r'''
best = pipe.iloc[-1]
print(f"GPU: {info['gpu_name']} | CPU: {info['cpu_name']} (1 thread)")
print(f"Largest image {int(best['size'])}x{int(best['size'])}: CPU {best['cpu_ms']:.1f} ms, "
      f"GPU kernels {best['gpu_kernels_ms']:.3f} ms ({best['speedup_kernels']:.1f}x), "
      f"GPU end-to-end {best['gpu_gpu_total_ms']:.3f} ms ({best['speedup_end_to_end']:.1f}x), "
      f"transfers {best['transfer_fraction'] * 100:.0f}% of GPU time")
print("All GPU outputs identical to CPU:", bool(validation["all_exact"].all() and pipe["matches_cpu"].all()
                                                and ops["matches_cpu"].all() and blocks["matches_cpu"].all()))
''')

# =============================================================================
# 15. Team
# =============================================================================
md(r"""
## 15. Team Information – TEAM 12

| # | Member | Main responsibility |
|---|---|---|
| 1 | Ahmed Salah Gioshi Elshenawy | CPU algorithms and sequential reference implementation |
| 2 | Ahmed Wael Shenif Mahmoud | CUDA baseline kernels (histogram, equalization, Sobel) |
| 3 | Ahmed Hashem Ahmed Saleh | CUDA optimisation (shared-memory and separable Gaussian, block tuning) |
| 4 | Mohamed El Sayed Abdelaziz El Sayed | Testing, benchmarking and performance graphs |
| 5 | Abdullah Mohamed Khalifa Mansour | Integration, dataset, notebook and presentation |

Cairo University – Faculty of Engineering · SBE 4030 – Applied Parallel Computing in Medical Fields

*Data:* IXI dataset, <https://brain-development.org/ixi-dataset/>, CC BY-SA 3.0.
""")
code(r'''
# Package all measurements and figures (Colab: also triggers a download).
import shutil
archive = shutil.make_archive(os.path.join(WORK_DIR, "team12_results"), "zip", RESULTS_DIR)
print("Results archive:", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
''')

# =============================================================================
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "name": "Team12_CUDA_MRI_Enhancement.ipynb"},
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
