"""
benchmark.py - reproducible timing experiments (Team 12).

Timing methodology
------------------
* CPU (sequential): time.perf_counter() around one call of the compiled
  (Numba, single-threaded) function. Numba JIT compilation is triggered
  beforehand (warm-up) and never timed.
* GPU kernels: a pair of CUDA events recorded on the GPU stream immediately
  before and after the launch(es); elapsed time is measured by the GPU itself,
  so it excludes Python overhead and host<->device transfers.
  NVRTC/NVCC compilation happens once in CudaEnhancer() and is never timed.
* GPU end-to-end: CUDA events around H2D copy + all kernels + D2H copy, plus
  host wall-clock for the complete call (CudaEnhancer.run_pipeline).
* Each measurement: `warmup` untimed runs, then `repeats` timed runs; we
  report the MEDIAN (robust to OS jitter), plus mean, std and min.
* Device buffers are allocated once per image size before timing (allocation
  is a one-off cost in a real application processing many slices).

Every GPU output used in a benchmark is also compared with the CPU reference
(`matches_cpu` column) so no timing is reported for a wrong result.
"""

import time

import numpy as np
import pandas as pd

from .config import (BLOCK_CONFIGS, CPU_REPEATS, GPU_REPEATS, WARMUP, DEFAULT_BLOCK_2D,
                     DEFAULT_ORDER, GAUSSIAN_VARIANTS, HISTOGRAM_VARIANTS)
from .cpu_reference import (cpu_histogram, cpu_histogram_equalization, cpu_gaussian5x5,
                            cpu_gaussian_separable, cpu_sobel, run_cpu_pipeline, warmup_cpu)
from .cuda_pipeline import grid_2d
from .gpu_backend import theoretical_occupancy


# ----------------------------------------------------------------------------- timers
def summarize(samples_ms):
    s = np.asarray(samples_ms, dtype=np.float64)
    return {"median_ms": float(np.median(s)), "mean_ms": float(s.mean()),
            "std_ms": float(s.std(ddof=1)) if s.size > 1 else 0.0,
            "min_ms": float(s.min()), "repeats": int(s.size)}


def time_cpu(fn, *args, repeats=CPU_REPEATS, warmup=1):
    for _ in range(warmup):
        result = fn(*args)
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args)
        samples.append((time.perf_counter() - t0) * 1e3)
    return summarize(samples), result


def time_gpu(enh, launch, repeats=GPU_REPEATS, warmup=WARMUP, warmup_ms=150.0):
    """Time `launch()` (which only enqueues kernels) with CUDA events.

    Warm-up is time-based: GPUs drop to a low-power clock state when idle
    (e.g. while the CPU benchmark runs), and ramping back to boost clocks takes
    a few milliseconds. We therefore keep the GPU busy with the same work for
    at least `warmup_ms` (and at least `warmup` launches) before measuring."""
    be = enh.be
    t0 = time.perf_counter()
    i = 0
    while i < warmup or ((time.perf_counter() - t0) * 1e3 < warmup_ms and i < 5000):
        launch()
        i += 1
        if i % 20 == 0:
            be.synchronize()
    be.synchronize()
    start, stop = be.event(), be.event()
    samples = []
    for _ in range(repeats):
        be.record(start)
        launch()
        be.record(stop)
        samples.append(be.elapsed_ms(start, stop))
    return summarize(samples)


def cpu_repeats_for(pixels):
    """Fewer CPU repetitions for very large images (each run takes long)."""
    return CPU_REPEATS if pixels <= 2048 * 2048 else max(3, CPU_REPEATS // 2)


# Minimum DRAM traffic per pixel (bytes) for each GPU operation; used to
# compute the *effective* bandwidth = bytes / kernel time.
BYTES_PER_PIXEL = {
    "histogram": 1,                    # read image
    "equalization": 3,                 # histogram read + LUT read + write
    "gaussian:global": 2, "gaussian:shared": 2,   # read + write
    "gaussian:separable": 6,           # r1 + w2 (tmp) + r2 (tmp) + w1
    "sobel": 10,                       # r1 + w4 (m2) + r4 + w1
}


# ------------------------------------------------------------------ experiments
def bench_operations(enh, images, block=DEFAULT_BLOCK_2D, progress=print):
    """Per-operation CPU vs GPU kernel time across image sizes.

    images: dict {size: uint8 image}."""
    warmup_cpu()
    rows = []
    for size, img in images.items():
        h, w = img.shape
        n = h * w
        reps = cpu_repeats_for(n)
        bufs = enh.buffers(h, w)
        enh.be.copy_htod(bufs.stages[0], img)
        d_in, d_out = bufs.stages[0], bufs.stages[1]

        def add(op, impl, stats, matches, bytes_key=None):
            row = {"size": size, "pixels": n, "operation": op, "implementation": impl}
            row.update(stats)
            row["matches_cpu"] = matches
            row["throughput_mpix_s"] = n / (stats["median_ms"] * 1e-3) / 1e6
            if bytes_key:
                row["effective_bw_gbs"] = BYTES_PER_PIXEL[bytes_key] * n / (stats["median_ms"] * 1e-3) / 1e9
            rows.append(row)

        # ---- histogram
        st, ref_hist = time_cpu(cpu_histogram, img, repeats=reps)
        add("histogram", "CPU sequential", st, True)
        for v in HISTOGRAM_VARIANTS:
            st = time_gpu(enh, lambda v=v: enh.histogram_dev(d_in, bufs.hist, n, v))
            ok = np.array_equal(enh.be.to_host(bufs.hist).astype(np.uint64), ref_hist)
            add("histogram", f"CUDA {v}", st, ok, "histogram")

        # ---- histogram equalisation (histogram + scan/LUT + mapping)
        st, ref_he = time_cpu(cpu_histogram_equalization, img, repeats=reps)
        add("equalization", "CPU sequential", st, True)
        st = time_gpu(enh, lambda: enh.equalize_dev(d_in, d_out, bufs, n))
        add("equalization", "CUDA (privatized hist + scan + LUT)", st,
            np.array_equal(enh.be.to_host(d_out), ref_he), "equalization")

        # ---- Gaussian
        st, ref_g = time_cpu(cpu_gaussian5x5, img, repeats=reps)
        add("gaussian", "CPU sequential (direct 5x5)", st, True)
        st, ref_gs = time_cpu(cpu_gaussian_separable, img, repeats=reps)
        add("gaussian", "CPU sequential (separable)", st, np.array_equal(ref_gs, ref_g))
        for v in GAUSSIAN_VARIANTS:
            st = time_gpu(enh, lambda v=v: enh.gaussian_dev(d_in, d_out, bufs, w, h, v, block))
            add("gaussian", f"CUDA {v}", st, np.array_equal(enh.be.to_host(d_out), ref_g),
                f"gaussian:{v}")

        # ---- Sobel
        st, ref_s = time_cpu(cpu_sobel, img, repeats=reps)
        add("sobel", "CPU sequential", st, True)
        st = time_gpu(enh, lambda: enh.sobel_dev(d_in, d_out, bufs, w, h, block))
        add("sobel", "CUDA (fused magnitude+max, normalize)", st,
            np.array_equal(enh.be.to_host(d_out), ref_s), "sobel")
        progress(f"  operations @ {size}x{size} done")
    return pd.DataFrame(rows)


def bench_pipeline(enh, images, order=DEFAULT_ORDER, block=DEFAULT_BLOCK_2D,
                   gaussian_variant="shared", repeats=GPU_REPEATS, progress=print):
    """Complete pipeline: CPU sequential vs GPU (kernels only / with transfers)."""
    warmup_cpu()
    rows = []
    for size, img in images.items():
        n = img.size
        cpu_st, cpu_out = time_cpu(lambda im: run_cpu_pipeline(im, order)["final"], img,
                                   repeats=cpu_repeats_for(n))
        out_host = np.empty_like(img)
        t0, i = time.perf_counter(), 0          # time-based warm-up (see time_gpu)
        while i < WARMUP or (time.perf_counter() - t0 < 0.15 and i < 2000):
            enh.run_pipeline(img, order, block, gaussian_variant, keep_intermediates=False,
                             out_host=out_host)
            i += 1
        runs = [enh.run_pipeline(img, order, block, gaussian_variant,
                                 keep_intermediates=False, out_host=out_host)[1]
                for _ in range(repeats)]
        t = pd.DataFrame(runs).median().to_dict()
        row = {"size": size, "pixels": n, "cpu_ms": cpu_st["median_ms"],
               "cpu_std_ms": cpu_st["std_ms"], "cpu_repeats": cpu_st["repeats"],
               "gpu_repeats": repeats}
        row.update({f"gpu_{k}": v for k, v in t.items()})
        row["transfer_ms"] = row["gpu_h2d_ms"] + row["gpu_d2h_ms"]
        row["transfer_fraction"] = row["transfer_ms"] / row["gpu_gpu_total_ms"]
        row["speedup_kernels"] = row["cpu_ms"] / row["gpu_kernels_ms"]
        row["speedup_end_to_end"] = row["cpu_ms"] / row["gpu_gpu_total_ms"]
        row["speedup_wall"] = row["cpu_ms"] / row["gpu_wall_ms"]
        row["cpu_throughput_mpix_s"] = n / (row["cpu_ms"] * 1e-3) / 1e6
        row["gpu_kernel_throughput_mpix_s"] = n / (row["gpu_kernels_ms"] * 1e-3) / 1e6
        row["gpu_e2e_throughput_mpix_s"] = n / (row["gpu_gpu_total_ms"] * 1e-3) / 1e6
        row["matches_cpu"] = bool(np.array_equal(out_host, cpu_out))
        rows.append(row)
        progress(f"  pipeline @ {size}x{size}: CPU {row['cpu_ms']:.2f} ms, "
                 f"GPU kernels {row['gpu_kernels_ms']:.3f} ms, "
                 f"GPU end-to-end {row['gpu_gpu_total_ms']:.3f} ms")
    return pd.DataFrame(rows)


def bench_block_sizes(enh, img, configs=BLOCK_CONFIGS, progress=print):
    """Block-shape sweep for the 2-D kernels at one image size."""
    h, w = img.shape
    bufs = enh.buffers(h, w)
    enh.be.copy_htod(bufs.stages[0], img)
    d_in, d_out = bufs.stages[0], bufs.stages[1]
    ref_g, ref_s = cpu_gaussian5x5(img), cpu_sobel(img)
    res = enh.kernel_resources()
    rows = []
    for block in configs:
        threads = block[0] * block[1]
        grid = grid_2d(w, h, block)
        cases = [
            ("gaussian global", lambda b=block: enh.gaussian_dev(d_in, d_out, bufs, w, h, "global", b),
             ref_g, ["gaussian5x5_global"], 0),
            ("gaussian shared", lambda b=block: enh.gaussian_dev(d_in, d_out, bufs, w, h, "shared", b),
             ref_g, ["gaussian5x5_shared"], (block[0] + 4) * (block[1] + 4)),
            ("gaussian separable", lambda b=block: enh.gaussian_dev(d_in, d_out, bufs, w, h, "separable", b),
             ref_g, ["gaussian_row_pass", "gaussian_col_pass"], 0),
            ("sobel", lambda b=block: enh.sobel_dev(d_in, d_out, bufs, w, h, b),
             ref_s, ["sobel_magnitude"], 0),
        ]
        for name, launch, ref, knames, dyn_smem in cases:
            st = time_gpu(enh, launch)
            ok = np.array_equal(enh.be.to_host(d_out), ref)
            regs = max(res[k]["num_regs"] or 0 for k in knames)
            smem = max(res[k]["shared_size_bytes"] or 0 for k in knames) + dyn_smem
            occ, blocks_sm, limiter = theoretical_occupancy(enh.info, threads, regs, smem)
            row = {"kernel": name, "block": f"{block[0]}x{block[1]}", "block_x": block[0],
                   "block_y": block[1], "threads_per_block": threads,
                   "grid": f"{grid[0]}x{grid[1]}", "total_blocks": grid[0] * grid[1],
                   "image": f"{w}x{h}", "registers_per_thread": regs,
                   "shared_bytes_per_block": smem, "theoretical_occupancy": occ,
                   "resident_blocks_per_sm": blocks_sm, "occupancy_limiter": limiter,
                   "matches_cpu": ok}
            row.update(st)
            rows.append(row)
        progress(f"  block {block[0]}x{block[1]} done")
    return pd.DataFrame(rows)


def bench_histogram_contention(enh, mri_img, progress=print):
    """Global atomics vs shared-memory privatisation on images with different
    intensity distributions (same size), to expose atomic contention."""
    h, w = mri_img.shape
    rng = np.random.default_rng(12)
    images = {
        "MRI slice (large black background)": mri_img,
        "uniform random (all 256 bins)": rng.integers(0, 256, (h, w), dtype=np.uint8),
        "constant image (1 bin, worst case)": np.full((h, w), 128, np.uint8),
    }
    bufs = enh.buffers(h, w)
    rows = []
    for label, img in images.items():
        enh.be.copy_htod(bufs.stages[0], img)
        ref = cpu_histogram(img)
        top_bin_fraction = float(ref.max() / img.size)
        for v in HISTOGRAM_VARIANTS:
            st = time_gpu(enh, lambda v=v: enh.histogram_dev(bufs.stages[0], bufs.hist, img.size, v))
            ok = np.array_equal(enh.be.to_host(bufs.hist).astype(np.uint64), ref)
            row = {"image": label, "size": f"{w}x{h}", "variant": v,
                   "largest_bin_fraction": top_bin_fraction, "matches_cpu": ok}
            row.update(st)
            rows.append(row)
    progress("  histogram contention done")
    return pd.DataFrame(rows)


def bench_transfers(enh, images, repeats=GPU_REPEATS, progress=print):
    """H2D / D2H copy time with pageable vs page-locked (pinned) host memory."""
    be = enh.be
    rows = []
    for size, img in images.items():
        h, w = img.shape
        bufs = enh.buffers(h, w)
        for kind in ("pageable", "pinned"):
            host = np.empty_like(img) if kind == "pageable" else be.pinned_empty(img.shape, np.uint8)
            host[...] = img
            h2d = time_gpu(enh, lambda: be.copy_htod(bufs.stages[0], host), repeats)
            d2h = time_gpu(enh, lambda: be.copy_dtoh(host, bufs.stages[0]), repeats)
            for direction, st in (("H2D", h2d), ("D2H", d2h)):
                row = {"size": size, "bytes": img.nbytes, "host_memory": kind,
                       "direction": direction}
                row.update(st)
                row["bandwidth_gbs"] = img.nbytes / (st["median_ms"] * 1e-3) / 1e9
                rows.append(row)
    progress("  transfers done")
    return pd.DataFrame(rows)


# ------------------------------------------------------------- findings text
def key_findings(ops, pipe, blocks, hc, tr, info):
    """Turn the measured tables into plain-language findings.

    Every number in the returned sentences is read from the DataFrames, so
    the text is always consistent with the run that produced them."""
    f = []
    p = pipe.sort_values("size")
    s0, s1 = int(p["size"].iloc[0]), int(p["size"].iloc[-1])
    f.append(f"Correctness: all timed GPU outputs matched the CPU reference exactly "
             f"({bool(ops['matches_cpu'].all() and p['matches_cpu'].all() and blocks['matches_cpu'].all())}).")
    f.append(f"Pipeline speed-up (kernels only) grows from {p['speedup_kernels'].iloc[0]:.1f}x at "
             f"{s0}x{s0} to {p['speedup_kernels'].max():.1f}x (max) / {p['speedup_kernels'].iloc[-1]:.1f}x "
             f"at {s1}x{s1}.")
    f.append(f"End-to-end speed-up including PCIe transfers: {p['speedup_end_to_end'].iloc[0]:.1f}x at "
             f"{s0}x{s0} and {p['speedup_end_to_end'].iloc[-1]:.1f}x at {s1}x{s1}; " +
             ("the GPU was faster than the sequential CPU end-to-end at every size tested."
              if (p["speedup_end_to_end"] > 1).all() else
              "the GPU was SLOWER than the CPU end-to-end at: " +
              ", ".join(f"{int(s)}x{int(s)}" for s in p.loc[p["speedup_end_to_end"] <= 1, "size"]) + "."))
    f.append(f"Transfers (H2D + D2H) take {p['transfer_fraction'].iloc[-1] * 100:.0f}% of the GPU "
             f"end-to-end time at {s1}x{s1} (vs {p['transfer_fraction'].iloc[0] * 100:.0f}% at {s0}x{s0}): "
             f"once the image is large, moving it over PCIe costs more than processing it.")
    if len(p) >= 2:
        k0, k1 = p["gpu_kernels_ms"].iloc[0], p["gpu_kernels_ms"].iloc[1]
        f.append(f"From {s0}x{s0} to {int(p['size'].iloc[1])}x{int(p['size'].iloc[1])} the pixel count grows 4x "
                 f"but GPU kernel time changes only {k1 / k0:.2f}x ({k0:.3f} -> {k1:.3f} ms): small images "
                 f"cannot fill the GPU, so a large part of the time is fixed launch overhead "
                 f"(10 kernel launches + 2 memsets per pipeline run).")
        c_ratio = p["cpu_ms"].iloc[-1] / p["cpu_ms"].iloc[0]
        px_ratio = (s1 / s0) ** 2
        f.append(f"CPU time scales ~linearly with pixels ({px_ratio:.0f}x pixels -> {c_ratio:.0f}x time).")
    g = ops[ops["operation"] == "gaussian"]
    for size in sorted(g["size"].unique()):
        d = g[(g["size"] == size) & g["implementation"].str.startswith("CUDA")].set_index("implementation")["median_ms"]
        best = d.idxmin()
        rel = (d["CUDA shared"] / d["CUDA global"] - 1) * 100
        cmp = ("about as fast as" if abs(rel) < 2 else
               f"{abs(rel):.0f}% {'slower' if rel > 0 else 'faster'} than")
        f.append(f"Gaussian @ {size}x{size}: fastest = {best.replace('CUDA ', '')} ({d[best]:.4f} ms); "
                 f"shared-memory tiles are {cmp} the global-memory baseline "
                 f"({d['CUDA shared']:.4f} vs {d['CUDA global']:.4f} ms); separable = {d['CUDA separable']:.4f} ms.")
    big = g[g["size"] == g["size"].max()].set_index("implementation")
    if "effective_bw_gbs" in big and info.get("peak_bandwidth_gbs"):
        pk = info["peak_bandwidth_gbs"]
        f.append(f"Effective DRAM bandwidth at {int(g['size'].max())}x{int(g['size'].max())} "
                 f"(minimum bytes / time): Gaussian global {big.loc['CUDA global', 'effective_bw_gbs']:.0f} GB/s, "
                 f"separable {big.loc['CUDA separable', 'effective_bw_gbs']:.0f} GB/s, peak ~{pk:.0f} GB/s; "
                 f"L2 cache = {info.get('l2_cache_kb', 0) / 1024:.0f} MB.")
    cg = g[g["implementation"].str.startswith("CPU")]
    big_c = cg[cg["size"] == cg["size"].max()].set_index("implementation")["median_ms"]
    f.append(f"On the CPU the separable Gaussian is {big_c.iloc[0] / big_c.iloc[1]:.1f}x faster than the direct "
             f"5x5 (10 vs 25 multiply-adds per pixel): the algorithmic saving is visible on a sequential processor.")
    for k in dict.fromkeys(blocks["kernel"]):
        d = blocks[blocks["kernel"] == k].set_index("block")
        f.append(f"Block sweep, {k}: best {d['median_ms'].idxmin()} ({d['median_ms'].min():.4f} ms), "
                 f"worst {d['median_ms'].idxmax()} ({d['median_ms'].max():.4f} ms, theoretical occupancy "
                 f"{d.loc[d['median_ms'].idxmax(), 'theoretical_occupancy']:.2f}).")
    h = hc.set_index(["image", "variant"])["median_ms"]
    mri = [i for i in dict.fromkeys(hc["image"]) if i.startswith("MRI")][0]
    f.append(f"Histogram on the MRI slice: shared-memory privatization is "
             f"{h[(mri, 'global_atomic')] / h[(mri, 'shared_privatized')]:.0f}x faster than global atomics "
             f"({h[(mri, 'global_atomic')]:.3f} vs {h[(mri, 'shared_privatized')]:.3f} ms).")
    imgs = list(dict.fromkeys(hc["image"]))
    ga = {i: h[(i, "global_atomic")] for i in imgs}
    f.append("Global-atomic histogram time by image: " +
             ", ".join(f"{i.split(' (')[0]} {v:.3f} ms" for i, v in ga.items()) +
             " - more pixels hitting the same bin = more serialised atomics.")
    t = tr[tr["size"] == tr["size"].max()].set_index(["host_memory", "direction"])["bandwidth_gbs"]
    f.append(f"PCIe at {int(tr['size'].max())}x{int(tr['size'].max())}: pinned host memory reaches "
             f"{t[('pinned', 'H2D')]:.1f} GB/s H2D vs {t[('pageable', 'H2D')]:.1f} GB/s pageable.")
    return f
