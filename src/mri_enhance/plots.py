"""
plots.py - figures generated ONLY from measured benchmark tables (Team 12).

Every chart function takes the pandas DataFrame produced by benchmark.py (or
the CSV saved from it) and writes a PNG. No value is typed in by hand.

Style: one y-axis per chart, thin marks, recessive hairline grid, a legend for
>= 2 series, text in neutral inks, categorical colours in a fixed order.
"""

import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Fixed categorical order (validated default palette, light surface).
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA, C_GREEN, C_VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
SERIES = [C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA, C_GREEN, C_VIOLET]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def apply_style():
    matplotlib.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT, "text.color": TEXT,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9.5,
    })


apply_style()


def _line(ax, x, y, color, label, marker="o"):
    ax.plot(x, y, color=color, label=label, marker=marker, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, linewidth=2)


def _size_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}²" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Image size (pixels, N x N)")


def _subtitle(fig, text):
    """Grey caption under the x-axis label (method / hardware note)."""
    ax = fig.axes[0]
    ax.text(0.0, -0.2, text, color=TEXT2, fontsize=8.5, ha="left", va="top",
            transform=ax.transAxes)


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _fmt_ms(v):
    return f"{v:.3g} ms" if v < 100 else f"{v:,.0f} ms"


# ---------------------------------------------------------------- 1. time vs size
def fig_pipeline_time(pipe, path, hw=""):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    s = pipe["size"].to_numpy()
    series = [("CPU sequential", pipe["cpu_ms"], C_BLUE),
              ("GPU end-to-end (H2D + kernels + D2H)", pipe["gpu_gpu_total_ms"], C_ORANGE),
              ("GPU kernels only", pipe["gpu_kernels_ms"], C_AQUA)]
    for label, y, c in series:
        _line(ax, s, y, c, label)
        ax.annotate(_fmt_ms(float(y.iloc[-1])), (s[-1], y.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_yscale("log")
    _size_axis(ax, s)
    ax.set_ylabel("Execution time (ms, log scale)")
    ax.set_title("Complete pipeline: CPU sequential vs CUDA")
    ax.legend(loc="upper left")
    ax.set_xlim(s[0] / 1.3, s[-1] * 1.9)
    _subtitle(fig, f"Median of repeated runs. {hw}")
    return _save(fig, path)


# ------------------------------------------------------------------- 2. speedup
def fig_speedup(pipe, path, hw=""):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    s = pipe["size"].to_numpy()
    for label, col, c in [("Kernels only", "speedup_kernels", C_AQUA),
                          ("End-to-end (incl. transfers)", "speedup_end_to_end", C_ORANGE)]:
        y = pipe[col]
        _line(ax, s, y, c, label)
        ax.annotate(f"{y.iloc[-1]:.0f}x", (s[-1], y.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.axhline(1.0, color="#9e9e9e", linewidth=1)
    ax.annotate("break-even (1x)", (s[0], 1.0), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=TEXT2)
    ax.set_yscale("log")
    _size_axis(ax, s)
    ax.set_ylabel("Speed-up over CPU sequential (x, log scale)")
    ax.set_title("Pipeline speed-up vs image size")
    ax.legend(loc="upper left")
    ax.set_xlim(s[0] / 1.3, s[-1] * 1.6)
    _subtitle(fig, f"Speed-up = CPU time / GPU time. {hw}")
    return _save(fig, path)


# ------------------------------------------------------------- 3. throughput
def fig_throughput(pipe, path, hw=""):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    s = pipe["size"].to_numpy()
    for label, col, c in [("CPU sequential", "cpu_throughput_mpix_s", C_BLUE),
                          ("GPU end-to-end", "gpu_e2e_throughput_mpix_s", C_ORANGE),
                          ("GPU kernels only", "gpu_kernel_throughput_mpix_s", C_AQUA)]:
        _line(ax, s, pipe[col], c, label)
    ax.set_yscale("log")
    _size_axis(ax, s)
    ax.set_ylabel("Throughput (megapixels / s, log scale)")
    ax.set_title("Pipeline throughput vs image size")
    ax.legend(loc="center right")
    _subtitle(fig, f"Throughput = pixels / median execution time. {hw}")
    return _save(fig, path)


# --------------------------------------------------- 4. kernel vs end-to-end
def fig_time_breakdown(pipe, path, order=("equalize", "gaussian", "sobel"), hw=""):
    parts = [("H2D copy", "gpu_h2d_ms", C_BLUE)]
    names = {"equalize": "Histogram equalization", "gaussian": "Gaussian 5x5",
             "sobel": "Sobel"}
    colors = [C_ORANGE, C_AQUA, C_YELLOW]
    for st, c in zip(order, colors):
        parts.append((names[st], f"gpu_{st}_ms", c))
    parts.append(("D2H copy", "gpu_d2h_ms", C_MAGENTA))
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(pipe) + 1.8))
    labels = [f"{s}²" for s in pipe["size"]]
    y = np.arange(len(pipe))
    total = sum(pipe[col] for _, col, _ in parts)
    left = np.zeros(len(pipe))
    for name, col, c in parts:
        frac = (pipe[col] / total * 100).to_numpy()
        ax.barh(y, frac, left=left, color=c, label=name, height=0.55,
                edgecolor="white", linewidth=2)
        left += frac
    for yi, (_, r) in zip(y, pipe.iterrows()):
        ax.annotate(f"{r['gpu_gpu_total_ms']:.3g} ms total", (100, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of GPU end-to-end time (%)")
    ax.set_ylabel("Image size")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where the GPU time goes: transfers vs kernels")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.18 if len(pipe) > 3 else -0.3),
              fontsize=8.5)
    return _save(fig, path)


# ------------------------------------------------------ 5. Gaussian variants
def fig_gaussian_variants(ops, path, hw=""):
    g = ops[ops["operation"] == "gaussian"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sizes = sorted(g["size"].unique())
    variants = [("CUDA global", "Global memory (baseline)", C_BLUE),
                ("CUDA shared", "Shared-memory tiles", C_ORANGE),
                ("CUDA separable", "Separable (row + column)", C_AQUA)]
    for impl, label, c in variants:
        d = g[g["implementation"] == impl].sort_values("size")
        _line(ax, d["size"].to_numpy(), d["median_ms"].to_numpy(), c, label)
    ax.set_yscale("log")
    _size_axis(ax, np.array(sizes))
    ax.set_ylabel("Kernel time (ms, log scale)")
    ax.set_title("5x5 Gaussian: three CUDA implementations")
    ax.legend(loc="upper left")
    _subtitle(fig, f"Kernel time only (CUDA events), block 16x16. {hw}")
    return _save(fig, path)


def fig_gaussian_relative(ops, path, size, hw=""):
    """Bar chart at one size: each implementation's time relative to the
    global-memory baseline (lower is better)."""
    g = ops[(ops["operation"] == "gaussian") & (ops["size"] == size)]
    base = float(g[g["implementation"] == "CUDA global"]["median_ms"].iloc[0])
    impls = [("CUDA global", "Global memory"), ("CUDA shared", "Shared tiles"),
             ("CUDA separable", "Separable")]
    vals = [float(g[g["implementation"] == i]["median_ms"].iloc[0]) for i, _ in impls]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(impls))
    ax.barh(y, vals, color=C_BLUE, height=0.5)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.3f} ms ({v / base:.2f}x baseline)", (v, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in impls])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.6)
    ax.set_xlabel("Kernel time (ms)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Gaussian variants at {size}x{size}")
    return _save(fig, path)


# ------------------------------------------------------------ 6. block sizes
def fig_block_sizes(blocks, path, hw=""):
    kernels = list(dict.fromkeys(blocks["kernel"]))
    fig, axes = plt.subplots(1, len(kernels), figsize=(3.0 * len(kernels), 3.6), sharey=False)
    for ax, k in zip(np.atleast_1d(axes), kernels):
        d = blocks[blocks["kernel"] == k]
        x = np.arange(len(d))
        vals = d["median_ms"].to_numpy()
        best = int(np.argmin(vals))
        colors = [C_BLUE if i == best else "#9dc8f7" for i in range(len(d))]
        ax.bar(x, vals, color=colors, width=0.55)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.3f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(d["block"], fontsize=9)
        ax.set_title(k.capitalize(), fontsize=11)
        ax.set_ylim(0, vals.max() * 1.25)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Kernel time (ms)")
    fig.suptitle(f"Block-size sweep at {blocks['image'].iloc[0]} (darker bar = fastest)",
                 x=0.0, ha="left", fontsize=12.5, fontweight="bold")
    fig.supxlabel("Threads per block (x by y)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------ 7. per-op speed-ups
def fig_operation_speedups(ops, path, hw=""):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    pairs = [("histogram", "CUDA shared_privatized", "Histogram (privatized)", C_BLUE),
             ("equalization", None, "Histogram equalization", C_ORANGE),
             ("gaussian", "CUDA shared", "Gaussian (shared tiles)", C_AQUA),
             ("sobel", None, "Sobel", C_YELLOW)]
    for op, impl, label, c in pairs:
        d = ops[ops["operation"] == op]
        cpu = d[d["implementation"].str.startswith("CPU sequential")].groupby("size")["median_ms"].first()
        gpu_rows = d[d["implementation"].str.startswith("CUDA")]
        if impl:
            gpu_rows = gpu_rows[gpu_rows["implementation"] == impl]
        gpu = gpu_rows.groupby("size")["median_ms"].first()
        sp = (cpu / gpu).dropna()
        _line(ax, sp.index.to_numpy(), sp.to_numpy(), c, label)
    ax.axhline(1.0, color="#9e9e9e", linewidth=1)
    ax.set_yscale("log")
    _size_axis(ax, np.array(sorted(ops["size"].unique())))
    ax.set_ylabel("Kernel speed-up over CPU (x, log scale)")
    ax.set_title("Speed-up of each operation (kernel time, no transfers)")
    ax.legend(loc="upper left")
    _subtitle(fig, f"CPU direct 5x5 Gaussian is the reference for the Gaussian. {hw}")
    return _save(fig, path)


# -------------------------------------------------- 8. histogram contention
def fig_histogram_contention(hc, path, hw=""):
    images = list(dict.fromkeys(hc["image"]))
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(images))
    h = 0.34
    for i, (v, label, c) in enumerate([("global_atomic", "Global-memory atomics", C_BLUE),
                                       ("shared_privatized", "Shared-memory privatized", C_ORANGE)]):
        vals = [float(hc[(hc["image"] == im) & (hc["variant"] == v)]["median_ms"].iloc[0])
                for im in images]
        ax.barh(y + (i - 0.5) * h, vals, height=h - 0.04, color=c, label=label)
        for yi, val in zip(y, vals):
            ax.annotate(f"{val:.3f} ms", (val, yi + (i - 0.5) * h), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(images)
    ax.invert_yaxis()
    ax.set_xlabel("Histogram kernel time (ms)")
    ax.set_xlim(0, hc["median_ms"].max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Atomic contention: histogram of a {hc['size'].iloc[0]} image")
    ax.legend(loc="lower right")
    return _save(fig, path)


# ----------------------------------------------------------- 9. transfers
def fig_transfers(tr, path, hw=""):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    combos = [("H2D", "pageable", C_BLUE, "o"), ("H2D", "pinned", C_ORANGE, "o"),
              ("D2H", "pageable", C_AQUA, "s"), ("D2H", "pinned", C_YELLOW, "s")]
    for d, m, c, mk in combos:
        r = tr[(tr["direction"] == d) & (tr["host_memory"] == m)].sort_values("size")
        _line(ax, r["size"].to_numpy(), r["bandwidth_gbs"].to_numpy(), c, f"{d}, {m} host memory", mk)
    _size_axis(ax, np.array(sorted(tr["size"].unique())))
    ax.set_ylabel("Achieved PCIe bandwidth (GB/s)")
    ax.set_title("Host <-> device transfer bandwidth")
    ax.legend(loc="upper left")
    return _save(fig, path)


# ============================================================ image figures
def fig_visual_results(original, he, gauss, sobel, enhanced, final, path, title=""):
    """The six required views + the enhanced intermediate.

    Row 1: original | its histogram | histogram-equalized | equalized histogram
    Row 2: Gaussian (of original) | Sobel (of original) | pipeline: HE -> Gaussian |
           final pipeline output: HE -> Gaussian -> Sobel"""
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.8))
    images = {(0, 0): ("1. Original MRI slice (IXI T2)", original),
              (0, 2): ("3. Histogram equalized", he),
              (1, 0): ("4. Gaussian 5x5 denoised", gauss),
              (1, 1): ("5. Sobel edge map", sobel),
              (1, 2): ("Enhanced: equalized + denoised", enhanced),
              (1, 3): ("6. Final pipeline output (HE > Gauss > Sobel)", final)}
    for (r, c), (t, im) in images.items():
        axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[r, c].set_title(t, fontsize=11)
        axes[r, c].axis("off")
    for (r, c), im, t, col in [((0, 1), original, "2. Original histogram", C_BLUE),
                               ((0, 3), he, "Histogram after equalization", C_ORANGE)]:
        ax = axes[r, c]
        ax.bar(np.arange(256), np.bincount(im.ravel(), minlength=256), color=col, width=1.0)
        ax.set_yscale("log")
        ax.set_xlim(0, 255)
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("Intensity (0-255)")
        ax.set_ylabel("Pixel count (log)")
        ax.grid(axis="x", visible=False)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def fig_cpu_gpu_difference(cpu_img, gpu_img, path, label):
    diff = np.abs(cpu_img.astype(np.int16) - gpu_img.astype(np.int16))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, im, t in [(axes[0], cpu_img, f"CPU sequential: {label}"),
                      (axes[1], gpu_img, f"CUDA: {label}")]:
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    m = axes[2].imshow(diff, cmap="Greys", vmin=0, vmax=max(1, int(diff.max())))
    axes[2].set_title(f"|CPU - CUDA|  (max = {int(diff.max())})", fontsize=11)
    axes[2].axis("off")
    fig.colorbar(m, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    return _save(fig, path)


def fig_order_comparison(original, outs_a, outs_b, label_a, label_b, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2))
    for row, (outs, label) in enumerate([(outs_a, label_a), (outs_b, label_b)]):
        keys = [k for k in outs if k != "final"]
        imgs = [outs[k] for k in keys]
        for col, (k, im) in enumerate(zip(keys, imgs)):
            axes[row, col].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[row, col].set_title(f"{label}\nstep {col + 1}: {k}", fontsize=10.5)
            axes[row, col].axis("off")
    fig.tight_layout()
    return _save(fig, path)
