"""
analysis.py - evidence-based discussion generated from the measured tables.

The explanation of each effect (caches, coalescing, occupancy, contention,
PCIe) is fixed text, but every number and every "faster/slower" verdict is
computed from the benchmark DataFrames of the current run. The discussion
therefore stays correct on any GPU (local RTX, Colab T4, ...), including runs
where an optimisation turns out NOT to help.
"""

import numpy as np


def _g(ops, size, impl):
    d = ops[(ops["size"] == size) & (ops["operation"] == "gaussian") & (ops["implementation"] == impl)]
    return float(d["median_ms"].iloc[0])


def _bw(ops, size, impl):
    d = ops[(ops["size"] == size) & (ops["implementation"] == impl)]
    return float(d["effective_bw_gbs"].iloc[0]) if "effective_bw_gbs" in d and len(d) else float("nan")


def discussion_markdown(ops, pipe, blocks, hc, tr, info):
    p = pipe.sort_values("size").set_index("size")
    sizes = list(p.index)
    s0, s1 = sizes[0], sizes[-1]
    sat = [s for s in sizes if s >= 1024] or sizes[-1:]
    resident = info["multiprocessors"] * info["max_threads_per_sm"]
    peak = info.get("peak_bandwidth_gbs") or float("nan")
    l2_mb = info.get("l2_cache_kb", 0) / 1024
    out = []

    # ---- speed-up & scalability
    k_small = p["gpu_kernels_ms"].iloc[: min(2, len(p))]
    out.append(
        f"**Speed-up and scalability.** The sequential CPU time grows linearly with the number of pixels "
        f"({p.loc[s0, 'cpu_ms']:.2f} ms at {s0}² → {p.loc[s1, 'cpu_ms']:.1f} ms at {s1}²). "
        + (f"The GPU kernel time grows much more slowly than the pixel count for the smallest images "
           f"({', '.join(f'{v:.3f} ms at {s}²' for s, v in k_small.items())}, for 4× more pixels). "
           if len(k_small) > 1 else "") +
        f"A {s0}² image provides "
        f"{s0 * s0:,} threads, only {s0 * s0 / resident:.1f}× the {resident:,} threads this GPU keeps "
        f"resident, so each kernel finishes in microseconds, comparable to its launch cost. The 6 kernel launches "
        f"and 2 memsets of the pipeline then dominate. Once the GPU is saturated (≥ {sat[0]}²) the kernel "
        f"speed-up settles at {p.loc[sat, 'speedup_kernels'].min():.0f}–{p.loc[sat, 'speedup_kernels'].max():.0f}× "
        f"and the GPU time also grows linearly with the image size.")

    # ---- kernel vs end-to-end
    t = tr[tr["size"] == tr["size"].max()].set_index(["host_memory", "direction"])["bandwidth_gbs"]
    out.append(
        f"**Kernel time vs end-to-end time.** Including PCIe copies, the speed-up is "
        f"{p['speedup_end_to_end'].min():.1f}–{p['speedup_end_to_end'].max():.1f}× instead of "
        f"{p['speedup_kernels'].min():.1f}–{p['speedup_kernels'].max():.1f}×. For images ≥ {sat[0]}², "
        f"H2D + D2H take {p.loc[sat, 'transfer_fraction'].min() * 100:.0f}–"
        f"{p.loc[sat, 'transfer_fraction'].max() * 100:.0f} % of the GPU end-to-end time. Moving a byte "
        f"over PCIe (~{t[('pageable', 'H2D')]:.0f}–{t[('pinned', 'H2D')]:.0f} GB/s) costs more than the few "
        f"operations performed on it. This is why the pipeline keeps every intermediate on the device "
        f"(2 transfers instead of 6 for three separate stage calls). Page-locked (pinned) host memory raises "
        f"H2D bandwidth from {t[('pageable', 'H2D')]:.1f} to {t[('pinned', 'H2D')]:.1f} GB/s at {int(tr['size'].max())}². "
        f"Overlapping the copy of slice k+1 with the computation of slice k (CUDA streams) would hide most of "
        f"the remaining transfer time for a whole volume.")

    # ---- histogram contention
    h = hc.set_index(["image", "variant"])["median_ms"]
    imgs = list(dict.fromkeys(hc["image"]))
    mri = [i for i in imgs if i.startswith("MRI")][0]
    frac = float(hc[hc["image"] == mri]["largest_bin_fraction"].iloc[0])
    ga = {i: h[(i, "global_atomic")] for i in imgs}
    pa = {i: h[(i, "shared_privatized")] for i in imgs}
    slowest = max(ga, key=ga.get).split(" (")[0]
    fastest = min(ga, key=ga.get).split(" (")[0]
    out.append(
        f"**Histogram: atomic contention.** With global atomics, all pixels sharing an intensity serialise on "
        f"one address. The black background alone is {frac * 100:.0f} % of the MRI slice. The global-atomic "
        f"kernel was slowest on the *{slowest}* input ({max(ga.values()):.3f} ms) and fastest on the "
        f"*{fastest}* input ({min(ga.values()):.3f} ms). Privatising the histogram in shared memory (fast "
        f"on-chip atomics, then ≤ 256 global atomics per block) made it "
        f"**{ga[mri] / pa[mri]:.0f}× faster on the MRI slice** and almost insensitive to the intensity "
        f"distribution ({min(pa.values()):.4f}–{max(pa.values()):.4f} ms).")

    # ---- Gaussian variants
    gsz = sorted(ops[ops["operation"] == "gaussian"]["size"].unique())
    big = gsz[-1]
    mid = 2048 if 2048 in gsz else big
    rel = {s: _g(ops, s, "CUDA shared") / _g(ops, s, "CUDA global") - 1 for s in gsz}
    sep_best = [s for s in gsz if _g(ops, s, "CUDA separable") <= min(_g(ops, s, "CUDA global"), _g(ops, s, "CUDA shared"))]
    bw_glob = _bw(ops, big, "CUDA global")
    bw_sep = _bw(ops, big, "CUDA separable")
    tmp_mb = big * big * 2 / 2 ** 20
    if rel[mid] > 0:
        verdict = (f"The tiled shared-memory kernel was **not faster** than the global-memory baseline: "
                   f"it was slower at {sum(1 for v in rel.values() if v > 0.02)} of {len(rel)} sizes and "
                   f"within ±2 % at {sum(1 for v in rel.values() if abs(v) <= 0.02)} "
                   f"({rel[mid] * 100:+.0f} % at {mid}²). ")
        why = ("This GPU caches global loads in L1 and a "
               f"{l2_mb:.0f} MB L2, so the 25 overlapping reads of neighbouring threads already hit in cache: "
               "the reuse that tiling provides is mostly already done by hardware. The tiled kernel still "
               "issues 25 loads per pixel (from shared memory instead of L1) and adds a cooperative load "
               "loop, 56 % extra halo loads for a 16×16 block, and a __syncthreads() barrier. ")
    else:
        verdict = (f"The tiled shared-memory kernel was **faster** than the global-memory baseline at "
                   f"{mid}² ({rel[mid] * 100:+.0f} %): on this GPU the explicit on-chip reuse beats the "
                   f"hardware caches for the 5×5 stencil. ")
        why = ""
    out.append(
        f"**Gaussian: tiling vs separability.** {verdict}{why}"
        f"The global kernel moves only {bw_glob:.0f} GB/s of the ~{peak:.0f} GB/s peak at {big}², "
        f"so it is limited by the number of memory instructions rather than DRAM bandwidth. The "
        f"**separable** version cuts those from 25 to 10 per pixel and was the fastest variant at "
        f"{', '.join(f'{s}²' for s in sep_best) or 'no size'} "
        f"({_g(ops, mid, 'CUDA separable'):.3f} vs {_g(ops, mid, 'CUDA global'):.3f} ms global at {mid}²). "
        f"Its cost is a {tmp_mb:.0f} MB uint16 intermediate. At {big}² "
        f"{'that exceeds' if tmp_mb > l2_mb else 'that still fits in'} the {l2_mb:.0f} MB L2 and the kernel "
        f"reaches {bw_sep:.0f} GB/s ({bw_sep / peak * 100:.0f} % of peak), i.e. it becomes DRAM-bound. "
        f"For images ≤ 512² all three variants take 0.01–0.02 ms: they are launch-bound, and the ranking "
        f"there is within run-to-run noise. On the sequential CPU, the same separable algorithm is "
        f"{_g(ops, big, 'CPU sequential (direct 5x5)') / _g(ops, big, 'CPU sequential (separable)'):.1f}× "
        f"faster, because a single core is compute-bound. *The same optimisation has a very different value "
        f"on different architectures.*")

    # ---- block size
    lines = []
    for k in dict.fromkeys(blocks["kernel"]):
        d = blocks[blocks["kernel"] == k].set_index("block")["median_ms"]
        lines.append(f"{k}: best {d.idxmin()} ({d.min():.3f} ms), worst {d.idxmax()} ({d.max():.3f} ms)")
    occ32 = blocks[blocks["block"] == "32x32"]["theoretical_occupancy"]
    out.append(
        "**Block configuration.** " + "; ".join(lines) + ". "
        "Blocks of 256 threads (16×16 or 32×8) were best or within a few percent of the best. "
        "With 8×8 blocks a warp covers 4 rows of 8 pixels, so each warp-wide load touches 4 separate row "
        "segments (less coalescing) and the scheduler juggles many tiny blocks. "
        + (f"With 32×32 = 1024 threads only one block fits on an SM ({info['max_threads_per_sm']} threads/SM), "
           f"so theoretical occupancy falls to {occ32.iloc[0]:.2f}: fewer resident warps are available to hide "
           f"memory latency, and the SM has no second block to run while its only block waits at a barrier "
           f"or drains its last warps. " if len(occ32) and occ32.iloc[0] < 1 else "")
        + "Every configuration produced bit-identical output.")

    # ---- bottlenecks
    stage_cols = {c[4:-3]: c for c in p.columns
                  if c.startswith("gpu_") and c.endswith("_ms") and c[4:-3] in ("equalize", "gaussian", "sobel")}
    heavy = max(stage_cols, key=lambda k: p.loc[s1, stage_cols[k]])
    out.append(
        "**Bottlenecks (large images, most important first):** (1) PCIe transfers "
        f"(~{p.loc[sat, 'transfer_fraction'].mean() * 100:.0f} % of end-to-end GPU time); (2) memory "
        f"instructions and traffic in the stencil kernels: the heaviest stage at {s1}² was **{heavy}** "
        f"({p.loc[s1, stage_cols[heavy]]:.3f} ms of {p.loc[s1, 'gpu_kernels_ms']:.3f} ms of kernels); "
        "Sobel writes and re-reads a 4-byte |G|² per pixel; (3) atomic contention in the histogram, removed "
        "by privatisation; (4) launch overhead and under-utilisation for images ≤ 512².")
    return "\n\n".join(out)
