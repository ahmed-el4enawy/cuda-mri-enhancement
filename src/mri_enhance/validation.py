"""
validation.py - CPU vs CUDA correctness suite used by the notebook (Team 12).

The same checks also exist as pytest tests (tests/test_cuda.py). Here they are
packaged as a function that returns a table, so the notebook can show the
evidence directly.
"""

import numpy as np
import pandas as pd

from .config import BLOCK_CONFIGS, GAUSSIAN_VARIANTS, HISTOGRAM_VARIANTS
from .cpu_reference import (cpu_histogram, cpu_histogram_equalization, cpu_gaussian5x5,
                            cpu_sobel, run_cpu_pipeline)
from .metrics import compare_images


def synthetic_phantom(h, w, rng):
    """Simple head-like phantom (dark background, bright ellipse, noise).
    Used only to test edge cases - it is NOT presented as an MRI scan."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2, w / 2
    img = np.zeros((h, w), np.float64)
    head = ((yy - cy) / (0.42 * h)) ** 2 + ((xx - cx) / (0.35 * w)) ** 2 <= 1
    img[head] = 110
    inner = ((yy - cy) / (0.12 * h)) ** 2 + ((xx - cx) / (0.08 * w)) ** 2 <= 1
    img[inner] = 200
    img += rng.normal(0, 6, (h, w)) * head
    return np.clip(img, 0, 255).astype(np.uint8)


def edge_case_images(seed=2026):
    rng = np.random.default_rng(seed)
    return {
        "1x1 single pixel": np.array([[77]], np.uint8),
        "5x3 tiny": rng.integers(0, 256, (5, 3), dtype=np.uint8),
        "123x457 non-square": rng.integers(0, 256, (123, 457), dtype=np.uint8),
        "257x255 not a block multiple": rng.integers(0, 256, (257, 255), dtype=np.uint8),
        "constant (128)": np.full((100, 70), 128, np.uint8),
        "constant (0)": np.zeros((40, 40), np.uint8),
        "low contrast (100-115)": rng.integers(100, 116, (128, 128), dtype=np.uint8),
        "high contrast (0/255)": (rng.integers(0, 2, (128, 128)) * 255).astype(np.uint8),
        "noisy phantom": synthetic_phantom(200, 160, rng),
        "sharp vertical step": np.hstack([np.zeros((50, 25), np.uint8),
                                          np.full((50, 25), 255, np.uint8)]),
        "1024x1024 random": rng.integers(0, 256, (1024, 1024), dtype=np.uint8),
    }


def validate_all(enh, images, blocks=BLOCK_CONFIGS):
    """Compare every CUDA kernel/variant/block with the CPU reference.

    Returns one row per (image, operation) with the WORST metrics over all
    variants and block shapes tested for that operation."""
    rows = []
    for name, img in images.items():
        checks = {}
        ref_h = cpu_histogram(img)
        checks["histogram"] = [compare_images(ref_h[None, :].astype(np.float64),
                                              enh.histogram(img, v)[None, :].astype(np.float64))
                               for v in HISTOGRAM_VARIANTS]
        checks["histogram equalization"] = [compare_images(cpu_histogram_equalization(img),
                                                           enh.histogram_equalization(img))]
        ref_g = cpu_gaussian5x5(img)
        checks["gaussian (3 variants x 4 blocks)"] = [
            compare_images(ref_g, enh.gaussian(img, v, b)) for v in GAUSSIAN_VARIANTS for b in blocks]
        ref_s = cpu_sobel(img)
        checks["sobel (4 blocks)"] = [compare_images(ref_s, enh.sobel(img, b)) for b in blocks]
        ref_p = run_cpu_pipeline(img)["final"]
        checks["full pipeline (3 variants)"] = [
            compare_images(ref_p, enh.run_pipeline(img, gaussian_variant=v)[0]["final"])
            for v in GAUSSIAN_VARIANTS]
        for op, ms in checks.items():
            rows.append({
                "image": name, "shape": f"{img.shape[0]}x{img.shape[1]}", "operation": op,
                "comparisons": len(ms),
                "max_abs_error": max(m["max_abs_error"] for m in ms),
                "mean_abs_error": max(m["mean_abs_error"] for m in ms),
                "rmse": max(m["rmse"] for m in ms),
                "psnr_db": min(m["psnr_db"] for m in ms),
                "all_exact": all(m["exact"] for m in ms),
            })
    return pd.DataFrame(rows)
