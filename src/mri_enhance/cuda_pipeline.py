"""
cuda_pipeline.py - host code for the CUDA-parallel implementation (Team 12).

Responsibilities of the host (CPU) side of a CUDA program:
  1. compile the kernels once (kernels/*.cu),
  2. allocate device (GPU global) memory,
  3. copy the input image host -> device (H2D),
  4. choose the launch configuration (grid, block, dynamic shared memory)
     and launch the kernels,
  5. copy the result device -> host (D2H),
  6. time everything with CUDA events.

The complete pipeline keeps every intermediate image in device memory: the
image crosses the PCIe bus exactly twice (one H2D upload, one D2H download)
no matter how many stages run.

Device memory used by the pipeline for a W x H image (see DeviceBuffers):
  stage images      (len(order)+1) x W*H x 1 B   uint8   input + each stage
  gaussian tmp      W*H x 2 B                    uint16  separable variant only
  sobel m2          W*H x 4 B                    uint32  squared gradient
  hist / cdf        256 x 4 B each               uint32
  lut               256 x 1 B                    uint8
  max_m2            4 B                          uint32
"""

import math
import time

import numpy as np

from .config import (DEFAULT_ORDER, DEFAULT_BLOCK_2D, DEFAULT_BLOCK_1D, NUM_BINS,
                     GAUSSIAN_VARIANTS, HISTOGRAM_VARIANTS)
from .gpu_backend import get_backend, load_kernel_source, KERNEL_FILES
from .cpu_reference import validate_image, check_order


def grid_1d(n, block):
    """Number of 1-D blocks needed to give every element its own thread."""
    return (math.ceil(n / block),)


def grid_2d(width, height, block):
    """(blocks in x, blocks in y) so that the grid covers the whole image.
    Ceiling division: the last row/column of blocks may stick out past the
    image border; those threads are masked by the bounds check in-kernel."""
    bx, by = block
    return (math.ceil(width / bx), math.ceil(height / by))


class DeviceBuffers:
    """All device allocations for one image size; allocated once, reused."""

    def __init__(self, be, height, width, n_stage_buffers):
        n = height * width
        self.shape = (height, width)
        self.stages = [be.empty((height, width), np.uint8) for _ in range(n_stage_buffers)]
        self.tmp16 = be.empty((height, width), np.uint16)
        self.m2 = be.empty((height, width), np.uint32)
        self.hist = be.empty((NUM_BINS,), np.uint32)
        self.cdf = be.empty((NUM_BINS,), np.uint32)
        self.lut = be.empty((NUM_BINS,), np.uint8)
        self.max_m2 = be.empty((1,), np.uint32)
        self.nbytes = n * (n_stage_buffers + 2 + 4) + NUM_BINS * 9 + 4


class CudaEnhancer:
    """Compiles the Team 12 kernels and runs them on the GPU."""

    def __init__(self, backend=None):
        self.be = backend or get_backend()
        self.info = self.be.device_info()
        self.kernels = {}
        # Compile each .cu file once; collect every extern "C" kernel.
        names = {
            "histogram": ["histogram_global_atomic", "histogram_shared_privatized"],
            "equalization": ["equalization_build_lut", "apply_lut"],
            "gaussian": ["gaussian5x5_global", "gaussian5x5_shared",
                         "gaussian_row_pass", "gaussian_col_pass"],
            "sobel": ["sobel_magnitude", "sobel_normalize"],
        }
        assert set(names) == set(KERNEL_FILES)
        self.modules = {}
        for f in KERNEL_FILES:
            mod = self.be.compile(load_kernel_source(f))
            self.modules[f] = mod
            for k in names[f]:
                self.kernels[k] = self.be.get_kernel(mod, k)
        self._buffers = {}
        # Histogram (privatised): cap the grid at one full "wave" of resident
        # blocks so each block's private histogram covers many pixels.
        self.hist_blocks_cap = self.info["multiprocessors"] * max(
            1, self.info["max_threads_per_sm"] // DEFAULT_BLOCK_1D)

    # ------------------------------------------------------------------ utils
    def buffers(self, height, width, n_stage_buffers=4):
        key = (height, width, n_stage_buffers)
        if key not in self._buffers:
            self._buffers.clear()          # keep only one size resident
            self._buffers[key] = DeviceBuffers(self.be, height, width, n_stage_buffers)
        return self._buffers[key]

    def kernel_resources(self):
        """Registers / static shared memory per kernel (from the compiler)."""
        return {k: v.attributes for k, v in self.kernels.items()}

    def launch_plan(self, width, height, block=DEFAULT_BLOCK_2D, block_1d=DEFAULT_BLOCK_1D):
        """Exact launch configuration used for every kernel on a W x H image.

        Returns a list of dicts (one per kernel launch) with grid, block,
        thread counts, shared memory and registers - the 'kernel
        configuration' table required by the project statement."""
        n = width * height
        g2 = grid_2d(width, height, block)
        g1 = grid_1d(n, block_1d)[0]
        gh = min(g1, self.hist_blocks_cap)
        tile = (block[0] + 4) * (block[1] + 4)
        rows = [
            ("histogram_global_atomic", "Histogram (baseline)", (g1, 1), (block_1d, 1), 0, "1 thread / pixel, global atomics"),
            ("histogram_shared_privatized", "Histogram (optimised)", (gh, 1), (block_1d, 1), 0, "grid-stride; 256-bin smem histogram / block"),
            ("equalization_build_lut", "HE: scan + LUT", (1, 1), (NUM_BINS, 1), 0, "1 thread / bin, Hillis-Steele scan"),
            ("apply_lut", "HE: mapping", (g1, 1), (block_1d, 1), 0, "1 thread / pixel, LUT in smem"),
            ("gaussian5x5_global", "Gaussian (global)", g2, block, 0, "1 thread / pixel, 25 global reads"),
            ("gaussian5x5_shared", "Gaussian (shared tile)", g2, block, tile, f"tile {(block[0] + 4)}x{(block[1] + 4)} B incl. 2-px halo"),
            ("gaussian_row_pass", "Gaussian (separable, pass 1)", g2, block, 0, "5 reads/px, uint16 out"),
            ("gaussian_col_pass", "Gaussian (separable, pass 2)", g2, block, 0, "5 reads/px, uint8 out"),
            ("sobel_magnitude", "Sobel |G|^2 + max", g2, block, 0, "warp-shuffle + smem reduction, 1 atomicMax / block"),
            ("sobel_normalize", "Sobel normalise", (g1, 1), (block_1d, 1), 0, "1 thread / pixel"),
        ]
        out = []
        for k, label, grid, blk, dyn, note in rows:
            a = self.kernels[k].attributes
            out.append({
                "kernel": k, "role": label,
                "grid (blocks)": f"{grid[0]} x {grid[1]}", "block (threads)": f"{blk[0]} x {blk[1]}",
                "threads/block": blk[0] * blk[1], "total blocks": grid[0] * grid[1],
                "total threads": grid[0] * grid[1] * blk[0] * blk[1],
                "registers/thread": a.get("num_regs"),
                "shared mem/block (B)": (a.get("shared_size_bytes") or 0) + dyn,
                "notes": note,
            })
        return out

    # ===================================================== device-level stages
    # All *_dev methods take device arrays, launch kernels asynchronously and
    # return immediately (no host synchronisation, no transfers).

    def histogram_dev(self, d_img, d_hist, n, variant="shared_privatized",
                      block=DEFAULT_BLOCK_1D):
        if variant not in HISTOGRAM_VARIANTS:
            raise ValueError(f"unknown histogram variant {variant}")
        self.be.memset_zero(d_hist)
        if variant == "global_atomic":
            grid = grid_1d(n, block)                       # 1 thread / pixel
            k = self.kernels["histogram_global_atomic"]
        else:
            grid = (min(grid_1d(n, block)[0], self.hist_blocks_cap),)  # grid-stride
            k = self.kernels["histogram_shared_privatized"]
        self.be.launch(k, grid, (block,), (d_img, d_hist, np.int32(n)))

    def equalize_dev(self, d_in, d_out, bufs, n, hist_variant="shared_privatized",
                     block=DEFAULT_BLOCK_1D):
        # (1) histogram
        self.histogram_dev(d_in, bufs.hist, n, hist_variant, block)
        # (2) scan + LUT: exactly ONE block of 256 threads (thread = bin)
        self.be.launch(self.kernels["equalization_build_lut"], (1,), (NUM_BINS,),
                       (bufs.hist, bufs.cdf, bufs.lut, np.int32(n)))
        # (3) mapping: 1 thread / pixel, LUT staged in shared memory
        self.be.launch(self.kernels["apply_lut"], grid_1d(n, block), (block,),
                       (d_in, d_out, bufs.lut, np.int32(n)))

    def gaussian_dev(self, d_in, d_out, bufs, width, height, variant="shared",
                     block=DEFAULT_BLOCK_2D):
        if variant not in GAUSSIAN_VARIANTS:
            raise ValueError(f"unknown Gaussian variant {variant}")
        grid = grid_2d(width, height, block)
        w, h = np.int32(width), np.int32(height)
        if variant == "global":
            self.be.launch(self.kernels["gaussian5x5_global"], grid, block, (d_in, d_out, w, h))
        elif variant == "shared":
            # Dynamic shared memory: one byte per tile pixel incl. 2-px halo.
            smem = (block[0] + 4) * (block[1] + 4)
            self.be.launch(self.kernels["gaussian5x5_shared"], grid, block,
                           (d_in, d_out, w, h), shared_mem=smem)
        else:  # separable: two launches, uint16 intermediate in global memory
            self.be.launch(self.kernels["gaussian_row_pass"], grid, block, (d_in, bufs.tmp16, w, h))
            self.be.launch(self.kernels["gaussian_col_pass"], grid, block, (bufs.tmp16, d_out, w, h))

    def sobel_dev(self, d_in, d_out, bufs, width, height, block=DEFAULT_BLOCK_2D,
                  block_1d=DEFAULT_BLOCK_1D):
        if (block[0] * block[1]) % 32 != 0:
            raise ValueError("Sobel block must contain a multiple of 32 threads (whole warps)")
        n = width * height
        self.be.memset_zero(bufs.max_m2)
        self.be.launch(self.kernels["sobel_magnitude"], grid_2d(width, height, block), block,
                       (d_in, bufs.m2, bufs.max_m2, np.int32(width), np.int32(height)))
        self.be.launch(self.kernels["sobel_normalize"], grid_1d(n, block_1d), (block_1d,),
                       (bufs.m2, bufs.max_m2, d_out, np.int32(n)))

    def stage_dev(self, stage, d_in, d_out, bufs, width, height, block=DEFAULT_BLOCK_2D,
                  gaussian_variant="shared", hist_variant="shared_privatized"):
        if stage == "equalize":
            self.equalize_dev(d_in, d_out, bufs, width * height, hist_variant)
        elif stage == "gaussian":
            self.gaussian_dev(d_in, d_out, bufs, width, height, gaussian_variant, block)
        elif stage == "sobel":
            self.sobel_dev(d_in, d_out, bufs, width, height, block)
        else:
            raise ValueError(stage)

    # ====================================================== host-level helpers
    # Upload -> run -> download. Convenient for testing single operations.

    def _upload(self, img, n_stage_buffers=4):
        img = validate_image(img)
        h, w = img.shape
        bufs = self.buffers(h, w, n_stage_buffers)
        self.be.copy_htod(bufs.stages[0], img)
        return img, bufs, h, w

    def histogram(self, img, variant="shared_privatized"):
        img, bufs, h, w = self._upload(img)
        self.histogram_dev(bufs.stages[0], bufs.hist, h * w, variant)
        return self.be.to_host(bufs.hist).astype(np.uint64)

    def histogram_equalization(self, img, hist_variant="shared_privatized", return_lut=False):
        img, bufs, h, w = self._upload(img)
        self.equalize_dev(bufs.stages[0], bufs.stages[1], bufs, h * w, hist_variant)
        out = self.be.to_host(bufs.stages[1])
        if return_lut:
            return (out, self.be.to_host(bufs.hist).astype(np.uint64),
                    self.be.to_host(bufs.cdf).astype(np.uint64), self.be.to_host(bufs.lut))
        return out

    def gaussian(self, img, variant="shared", block=DEFAULT_BLOCK_2D):
        img, bufs, h, w = self._upload(img)
        self.gaussian_dev(bufs.stages[0], bufs.stages[1], bufs, w, h, variant, block)
        return self.be.to_host(bufs.stages[1])

    def sobel(self, img, block=DEFAULT_BLOCK_2D):
        img, bufs, h, w = self._upload(img)
        self.sobel_dev(bufs.stages[0], bufs.stages[1], bufs, w, h, block)
        return self.be.to_host(bufs.stages[1])

    # ======================================================= complete pipeline
    def run_pipeline(self, img, order=DEFAULT_ORDER, block=DEFAULT_BLOCK_2D,
                     gaussian_variant="shared", hist_variant="shared_privatized",
                     keep_intermediates=True, out_host=None):
        """Run the whole pipeline on the GPU with ONE upload and ONE download.

        Timing (CUDA events on the default stream, all in milliseconds):
          h2d_ms          host -> device copy of the input image
          <stage>_ms      kernels of each stage (no transfers)
          kernels_ms      sum of all stage kernels  ("GPU compute time")
          d2h_ms          device -> host copy of the final image
          gpu_total_ms    first event -> last event = H2D + kernels + D2H
          wall_ms         host wall clock for the whole call (adds Python
                          launch overhead and synchronisation)
        """
        order = check_order(order)
        t_wall = time.perf_counter()
        img = validate_image(img)
        h, w = img.shape
        bufs = self.buffers(h, w, max(4, len(order) + 1))
        be = self.be

        ev = [be.event() for _ in range(len(order) + 3)]
        be.record(ev[0])
        be.copy_htod(bufs.stages[0], img)                      # H2D (once)
        be.record(ev[1])
        for s, stage in enumerate(order):                      # all on-device
            self.stage_dev(stage, bufs.stages[s], bufs.stages[s + 1], bufs, w, h,
                           block, gaussian_variant, hist_variant)
            be.record(ev[s + 2])
        final_dev = bufs.stages[len(order)]
        final = out_host if out_host is not None else np.empty((h, w), np.uint8)
        be.copy_dtoh(final, final_dev)                         # D2H (once)
        be.record(ev[-1])
        be.synchronize()
        wall_ms = (time.perf_counter() - t_wall) * 1e3

        timings = {"h2d_ms": be.elapsed_ms(ev[0], ev[1])}
        for s, stage in enumerate(order):
            timings[f"{stage}_ms"] = be.elapsed_ms(ev[s + 1], ev[s + 2])
        timings["kernels_ms"] = be.elapsed_ms(ev[1], ev[len(order) + 1])
        timings["d2h_ms"] = be.elapsed_ms(ev[len(order) + 1], ev[-1])
        timings["gpu_total_ms"] = be.elapsed_ms(ev[0], ev[-1])
        timings["wall_ms"] = wall_ms

        outputs = {}
        if keep_intermediates:                 # extra downloads, NOT timed
            for s, stage in enumerate(order):
                outputs[stage] = be.to_host(bufs.stages[s + 1])
        outputs["final"] = final
        return outputs, timings
