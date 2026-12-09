"""
metrics.py - numerical comparison and image-quality helpers (Team 12).
"""

import numpy as np


def compare_images(reference, test):
    """CPU-vs-GPU agreement metrics on the 0..255 scale.

    Returns max absolute error, mean absolute error, RMSE, PSNR (inf when the
    images are identical), the number of differing pixels and `exact`."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    mse = float(np.mean(diff ** 2))
    return {
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "rmse": float(np.sqrt(mse)),
        "psnr_db": float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)),
        "differing_pixels": int(np.count_nonzero(diff)),
        "exact": bool(mse == 0),
    }


def brain_and_background_masks(img, threshold=10):
    """Rough masks used to quantify noise amplification: pixels of the
    ORIGINAL slice above `threshold` are 'tissue', the rest 'background'.
    The background mask is shrunk by 3 px so that the skull border is not
    counted as background."""
    from scipy import ndimage
    tissue = ndimage.binary_fill_holes(np.asarray(img) > threshold)
    background = ndimage.binary_erosion(~tissue, iterations=3)
    return tissue, background


def region_stats(img, mask):
    v = np.asarray(img, dtype=np.float64)[mask]
    return {"mean": float(v.mean()) if v.size else float("nan"),
            "std": float(v.std()) if v.size else float("nan")}


def order_effect_table(original, outputs_by_order):
    """Quantify how the stage order changes noise and edges.

    outputs_by_order: {label: {stage: image, ..., 'final': edges}} produced by
    run_cpu_pipeline / run_pipeline with order (..., 'sobel'). For each order we
    report, on the image fed to Sobel (the 'enhanced' image):
      * background std  - residual noise in the air region (lower = cleaner)
      * tissue std      - spread of brain intensities (contrast)
    and on the Sobel output:
      * mean edge strength in background vs tissue, and their ratio
        (higher ratio = edges concentrated on anatomy rather than noise)."""
    tissue, background = brain_and_background_masks(original)
    rows = []
    for label, outs in outputs_by_order.items():
        stages = [k for k in outs if k != "final"]
        enhanced = outs[stages[-2]] if len(stages) >= 2 else original
        edges = outs["final"]
        bg_e, ti_e = region_stats(edges, background), region_stats(edges, tissue)
        rows.append({
            "order": label,
            "enhanced_background_std": region_stats(enhanced, background)["std"],
            "enhanced_tissue_std": region_stats(enhanced, tissue)["std"],
            "edges_background_mean": bg_e["mean"],
            "edges_tissue_mean": ti_e["mean"],
            "edge_tissue_to_background_ratio": ti_e["mean"] / max(bg_e["mean"], 1e-9),
        })
    return rows


def contrast_stats(img):
    """Global contrast descriptors: std of intensities and histogram entropy."""
    hist = np.bincount(np.asarray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return {"std": float(np.asarray(img, dtype=np.float64).std()),
            "entropy_bits": float(-(p * np.log2(p)).sum()),
            "levels_used": int((hist > 0).sum())}
