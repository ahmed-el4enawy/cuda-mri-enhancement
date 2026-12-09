# CUDA implementation

## Kernels (src/mri_enhance/kernels)
| File | Kernel | Grid × Block | Memory | Notes |
|---|---|---|---|---|
| histogram.cu | `histogram_global_atomic` | ⌈N/256⌉ × 256 | global atomics | 1 thread/pixel; baseline |
| | `histogram_shared_privatized` | min(⌈N/256⌉, #SM·⌊1536/256⌋) × 256 | 1 KiB shared | grid-stride loop (coarsening); zero → `__syncthreads` → count → `__syncthreads` → merge |
| equalization.cu | `equalization_build_lut` | 1 × 256 | 2 KiB shared (double buffer) | Hillis–Steele scan, `__syncthreads` per step; integer LUT |
| | `apply_lut` | ⌈N/256⌉ × 256 | 256 B shared LUT | barrier **before** the bounds check |
| gaussian.cu | `gaussian5x5_global` | ⌈W/bx⌉×⌈H/by⌉ × (bx,by) | constant weights | 25 cached global loads/px |
| | `gaussian5x5_shared` | same | (bx+4)(by+4) B dynamic shared | cooperative linearised tile load incl. clamped halo, `__syncthreads`, 25 shared loads/px |
| | `gaussian_row_pass`, `gaussian_col_pass` | same | uint16 intermediate in global | 5 + 5 loads/px |
| sobel.cu | `sobel_magnitude` | ⌈W/bx⌉×⌈H/by⌉ × (bx,by), bx·by % 32 = 0 | 128 B shared | integer Gx/Gy, |G|² to global; warp `__shfl_down_sync` max → shared → warp 0 → 1 `atomicMax`/block; **no early return** |
| | `sobel_normalize` | ⌈N/256⌉ × 256 | – | reads max from device memory (no host round-trip) |

Registers per thread reported by NVRTC 12.9 for sm_89: histogram 10, scan 20, apply_lut 10, Gaussian global 40, shared 33, row 18, col 22, Sobel magnitude 30, normalise 15. No local-memory spills.

## Thread indexing
```
x = blockIdx.x * blockDim.x + threadIdx.x;   // column
y = blockIdx.y * blockDim.y + threadIdx.y;   // row
grid = (ceil(W / bx), ceil(H / by));
if (x >= W || y >= H) return;                // overhanging threads of the last blocks
```
`threadIdx.x` runs along a row, so a warp reads consecutive bytes: **coalesced** accesses. Non-square sizes and sizes that are not multiples of the block size (e.g. 257×255, 123×457, 1×1) are covered by the tests.

## Synchronisation and race-freedom
* Shared-memory producers and consumers are separated by `__syncthreads()`: histogram zero/count/merge, tile load/compute, every scan step, LUT staging.
* No `__syncthreads()` is placed after a divergent return. `apply_lut` and `gaussian5x5_shared` bounds-check **after** the barrier, and `sobel_magnitude` never returns early.
* The scan uses ping-pong buffers, so no thread overwrites a value another thread reads in the same step.
* `cdf_min` has exactly one writer (the first non-empty bin).
* Many-writer global updates use atomics (`atomicAdd`, `atomicMax`). The integer max is order-independent, so results are deterministic (tested by repeated runs).

## Host side (cuda_pipeline.py)
* `CudaEnhancer()` compiles the 4 `.cu` files once (PyCUDA `SourceModule(no_extern_c=True, options=["-O3"])` or CuPy `RawModule(backend="nvrtc")`) and reads each kernel's registers and shared memory.
* `DeviceBuffers` allocates all memory for one image size once.
* `*_dev` methods enqueue kernels on the default stream with no host synchronisation. Stream order guarantees stage ordering.
* `run_pipeline()` records CUDA events: start → H2D → per stage → D2H, and also measures host wall-clock time.
* `launch_plan(W, H)` returns the exact grid/block/shared/register table (shown in the notebook).

## Course concept mapping
| Concept | Where | Evidence |
|---|---|---|
| Sequential vs parallel | `cpu_reference.py` vs `kernels/*.cu` | pipeline & per-op tables, Fig. 1/2/7 |
| Programming model, 2-D indexing | all 2-D kernels, `grid_2d()` | exact results on odd sizes |
| Global / shared / constant memory, registers | see table above | Gaussian variants, histogram variants |
| Synchronisation | barriers, atomics, warp shuffles | determinism + exactness tests |
| Locality & reuse | shared tile vs L1/L2 caching | `operations.csv`, discussion |
| Coalescing | row-major `threadIdx.x` mapping, tile load | 8×8 vs 32×8 block sweep |
| Warps / SIMT | warp-shuffle reduction, whole-warp block guard | `sobel_magnitude` |
| Occupancy | registers + smem → blocks/SM | occupancy table, `block_sizes.csv` |
| Thread granularity | 1 thread/pixel vs grid-stride histogram | Fig. 8 |
| Scalability, bottlenecks | 256² → 4096²; transfers vs kernels | Fig. 1, 2, 5, 6, 9 |
