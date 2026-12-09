"""
run_benchmarks.py - run every experiment of the Team 12 project and save the
raw measurements (CSV/JSON), figures (PNG) and a Markdown summary.

    python benchmarks/run_benchmarks.py                 # full run
    python benchmarks/run_benchmarks.py --quick         # smaller sizes, fewer repeats
    python benchmarks/run_benchmarks.py --tag colab_t4  # name of the results folder

Outputs go to benchmarks/results/<tag>/ (tag defaults to the GPU name). All
figures are generated from the CSV files written in the same run; nothing is
typed in by hand.
"""
import argparse
import json
import os
import re
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from mri_enhance import config, plots                               # noqa: E402
from mri_enhance.benchmark import (bench_operations, bench_pipeline, bench_block_sizes,  # noqa: E402
                                   bench_histogram_contention, bench_transfers)
from mri_enhance.cpu_reference import (run_cpu_pipeline, cpu_gaussian5x5, cpu_sobel,  # noqa: E402
                                       cpu_histogram_equalization, warmup_cpu)
from mri_enhance.cuda_pipeline import CudaEnhancer                     # noqa: E402
from mri_enhance.data import load_samples, prepare_ixi_samples, resize_uint8  # noqa: E402
from mri_enhance.metrics import compare_images, order_effect_table, contrast_stats  # noqa: E402
from mri_enhance.benchmark import key_findings                         # noqa: E402
from mri_enhance.analysis import discussion_markdown                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sizes", type=int, nargs="*", default=None)
    args = ap.parse_args()

    sample_dir = os.path.join(ROOT, "data", "samples")
    samples = load_samples(sample_dir) if os.path.isdir(sample_dir) else []
    if not samples:
        print("Preparing IXI samples (streaming download of 3 volumes)...")
        samples = prepare_ixi_samples(os.path.join(ROOT, "data", "raw"), sample_dir, 3)
    stem, base, meta = samples[0]
    print(f"Base image: {stem} {base.shape} {base.dtype}")

    enh = CudaEnhancer()
    info = enh.info
    tag = args.tag or re.sub(r"[^a-z0-9]+", "_", info["gpu_name"].lower()).strip("_")
    out = os.path.join(ROOT, "benchmarks", "results", tag)
    figs = os.path.join(out, "figures")
    os.makedirs(figs, exist_ok=True)
    print(f"GPU: {info['gpu_name']} via {info['backend']} -> results in {out}")

    sizes = args.sizes or ([256, 512, 1024] if args.quick else config.BENCH_SIZES)
    images = {s: resize_uint8(base, s) for s in sizes}
    hw = f"{info['gpu_name']} vs {info['cpu_name']} (1 thread)."
    t0 = time.time()

    # ------------------------------------------------------------ metadata
    meta_out = {"device": info, "kernel_resources": enh.kernel_resources(),
                "base_image": stem, "base_image_meta": meta, "sizes": sizes,
                "cpu_repeats": config.CPU_REPEATS, "gpu_repeats": config.GPU_REPEATS,
                "warmup": config.WARMUP, "statistic": "median",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "cpu_implementation": "Numba @njit, single thread, no fastmath",
                "notes": "Larger sizes are bicubic resamples of the 256x256 IXI slice; "
                         "resampling changes the workload, not the anatomical content."}

    # ------------------------------------------------------------ correctness
    print("Correctness on the real MRI slices ...")
    warmup_cpu()
    rows = []
    for s_stem, s_img, _ in samples:
        cpu = run_cpu_pipeline(s_img)
        for gvar in config.GAUSSIAN_VARIANTS:
            gpu, _ = enh.run_pipeline(s_img, gaussian_variant=gvar)
            for stage in list(config.DEFAULT_ORDER) + ["final"]:
                r = {"image": s_stem, "gaussian_variant": gvar, "stage": stage}
                r.update(compare_images(cpu[stage], gpu[stage]))
                rows.append(r)
    for s in sizes:
        img = images[s]
        for name, c, g in [("gaussian (shared)", cpu_gaussian5x5(img), enh.gaussian(img, "shared")),
                           ("sobel", cpu_sobel(img), enh.sobel(img)),
                           ("equalization", cpu_histogram_equalization(img),
                            enh.histogram_equalization(img))]:
            r = {"image": f"resampled {s}x{s}", "gaussian_variant": "-", "stage": name}
            r.update(compare_images(c, g))
            rows.append(r)
    correctness = pd.DataFrame(rows)
    correctness.to_csv(os.path.join(out, "correctness.csv"), index=False)
    print(f"  {int(correctness['exact'].sum())}/{len(correctness)} comparisons exact")

    # ------------------------------------------------------------ visual results
    cpu_outs = run_cpu_pipeline(base)
    gpu_outs, _ = enh.run_pipeline(base)
    plots.fig_visual_results(base, cpu_outs["equalize"], cpu_gaussian5x5(base), cpu_sobel(base),
                             cpu_outs["gaussian"], cpu_outs["final"],
                             os.path.join(figs, "visual_results.png"),
                             title=f"Team 12 pipeline on IXI slice {stem}")
    plots.fig_cpu_gpu_difference(cpu_outs["final"], gpu_outs["final"],
                                 os.path.join(figs, "cpu_vs_gpu_difference.png"),
                                 "final edge map")
    alt = ("gaussian", "equalize", "sobel")
    outs_alt = run_cpu_pipeline(base, alt)
    plots.fig_order_comparison(base, cpu_outs, outs_alt, "HE > Gaussian > Sobel",
                               "Gaussian > HE > Sobel", os.path.join(figs, "order_comparison.png"))
    order_rows = []
    for s_stem, s_img, _ in samples:
        for r in order_effect_table(s_img, {"HE > Gaussian > Sobel": run_cpu_pipeline(s_img),
                                            "Gaussian > HE > Sobel": run_cpu_pipeline(s_img, alt)}):
            r["image"] = s_stem
            order_rows.append(r)
    pd.DataFrame(order_rows).to_csv(os.path.join(out, "order_effect.csv"), index=False)
    contrast = [{"image": "original", **contrast_stats(base)},
                {"image": "equalized", **contrast_stats(cpu_outs["equalize"])}]
    pd.DataFrame(contrast).to_csv(os.path.join(out, "contrast_stats.csv"), index=False)

    # ------------------------------------------------------------ performance
    print("Per-operation timing ...")
    ops = bench_operations(enh, images)
    ops.to_csv(os.path.join(out, "operations.csv"), index=False)

    print("Complete pipeline timing ...")
    pipe = bench_pipeline(enh, images)
    pipe.to_csv(os.path.join(out, "pipeline.csv"), index=False)

    print("Gaussian variants inside the pipeline ...")
    pv = []
    for gvar in config.GAUSSIAN_VARIANTS:
        p = bench_pipeline(enh, {max(sizes): images[max(sizes)]}, gaussian_variant=gvar,
                           progress=lambda *_: None)
        p["gaussian_variant"] = gvar
        pv.append(p)
    pd.concat(pv).to_csv(os.path.join(out, "pipeline_gaussian_variants.csv"), index=False)

    block_size = 2048 if 2048 in images else max(sizes)
    print(f"Block-size sweep at {block_size}x{block_size} ...")
    blocks = bench_block_sizes(enh, images[block_size])
    blocks.to_csv(os.path.join(out, "block_sizes.csv"), index=False)

    print("Histogram contention ...")
    hc = bench_histogram_contention(enh, images[block_size])
    hc.to_csv(os.path.join(out, "histogram_contention.csv"), index=False)

    print("Transfers ...")
    tr = bench_transfers(enh, images)
    tr.to_csv(os.path.join(out, "transfers.csv"), index=False)

    meta_out["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "metadata.json"), "w") as f:
        json.dump(meta_out, f, indent=2, default=str)

    # ------------------------------------------------------------ figures
    print("Figures ...")
    plots.fig_pipeline_time(pipe, os.path.join(figs, "fig1_cpu_vs_gpu_time.png"), hw)
    plots.fig_speedup(pipe, os.path.join(figs, "fig2_speedup.png"), hw)
    plots.fig_gaussian_variants(ops, os.path.join(figs, "fig3_gaussian_variants.png"), hw)
    plots.fig_gaussian_relative(ops, os.path.join(figs, "fig3b_gaussian_relative.png"), max(sizes))
    plots.fig_block_sizes(blocks, os.path.join(figs, "fig4_block_sizes.png"))
    plots.fig_time_breakdown(pipe, os.path.join(figs, "fig5_kernel_vs_transfer.png"))
    plots.fig_throughput(pipe, os.path.join(figs, "fig6_throughput.png"), hw)
    plots.fig_operation_speedups(ops, os.path.join(figs, "fig7_operation_speedups.png"), hw)
    plots.fig_histogram_contention(hc, os.path.join(figs, "fig8_histogram_contention.png"))
    plots.fig_transfers(tr, os.path.join(figs, "fig9_transfers.png"))

    # ------------------------------------------------------------ summary
    write_summary(out, info, meta_out, correctness, ops, pipe, blocks, hc, tr)
    print(f"Done in {time.time() - t0:.0f} s -> {out}")


def _md(df, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in df.iterrows():
        body += "| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |\n"
    return head + body


def write_summary(out, info, meta, correctness, ops, pipe, blocks, hc, tr):
    s = [f"# Benchmark results - {info['gpu_name']}\n",
         f"Generated {meta['timestamp']} by `benchmarks/run_benchmarks.py` (all values measured).\n",
         "## Environment\n",
         _md(pd.DataFrame([info]).T.reset_index().rename(columns={"index": "property", 0: "value"}),
             ["property", "value"]),
         f"\nCPU reference: {meta['cpu_implementation']}. Repeats: CPU {meta['cpu_repeats']}, "
         f"GPU {meta['gpu_repeats']} (+{meta['warmup']} warm-up). Statistic: median.\n",
         "\n## Key findings (generated from the tables below)\n",
         "\n".join(f"* {x}" for x in key_findings(ops, pipe, blocks, hc, tr, info)) + "\n",
         "\n## Discussion (generated)\n",
         discussion_markdown(ops, pipe, blocks, hc, tr, info) + "\n",
         "\n## Correctness\n",
         f"{int(correctness['exact'].sum())} of {len(correctness)} CPU/GPU comparisons are exact "
         f"(max abs error over all: {correctness['max_abs_error'].max():.0f}).\n",
         "\n## Complete pipeline\n",
         _md(pipe, ["size", "cpu_ms", "gpu_h2d_ms", "gpu_kernels_ms", "gpu_d2h_ms",
                    "gpu_gpu_total_ms", "speedup_kernels", "speedup_end_to_end",
                    "transfer_fraction", "matches_cpu"],
             {"cpu_ms": "{:.3f}", "gpu_h2d_ms": "{:.4f}", "gpu_kernels_ms": "{:.4f}",
              "gpu_d2h_ms": "{:.4f}", "gpu_gpu_total_ms": "{:.4f}", "speedup_kernels": "{:.1f}",
              "speedup_end_to_end": "{:.1f}", "transfer_fraction": "{:.2f}"}),
         "\n## Per-operation times\n",
         _md(ops, ["size", "operation", "implementation", "median_ms", "std_ms",
                   "throughput_mpix_s", "matches_cpu"],
             {"median_ms": "{:.4f}", "std_ms": "{:.4f}", "throughput_mpix_s": "{:.1f}"}),
         "\n## Block-size sweep\n",
         _md(blocks, ["kernel", "block", "grid", "threads_per_block", "median_ms",
                      "registers_per_thread", "shared_bytes_per_block",
                      "theoretical_occupancy", "occupancy_limiter", "matches_cpu"],
             {"median_ms": "{:.4f}", "theoretical_occupancy": "{:.2f}"}),
         "\n## Histogram contention\n",
         _md(hc, ["image", "variant", "largest_bin_fraction", "median_ms", "matches_cpu"],
             {"median_ms": "{:.4f}", "largest_bin_fraction": "{:.3f}"}),
         "\n## Transfers\n",
         _md(tr, ["size", "host_memory", "direction", "median_ms", "bandwidth_gbs"],
             {"median_ms": "{:.4f}", "bandwidth_gbs": "{:.2f}"})]
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(s))


if __name__ == "__main__":
    main()
