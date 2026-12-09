"""
cpu_reference.py - SEQUENTIAL CPU implementation (the reference) - Team 12.

Every algorithm is written as explicit nested loops that visit one pixel at a
time, exactly as a C programmer would write it. The loops are compiled to
native machine code with Numba's @njit, in *single-threaded* mode
(no `parallel=True`, no `prange`, no fastmath). This gives a fair, compiled
sequential baseline: comparing against interpreted Python loops would make
the GPU speed-up look artificially huge.

The CPU code implements exactly the same arithmetic as the CUDA kernels
(integer Gaussian/Sobel, integer LUT rounding, float32 normalisation), so CPU
and GPU outputs are expected to be bit-identical; the test-suite checks this.

Public API (all take / return 2-D uint8 numpy arrays unless stated):
    cpu_histogram(img)                -> uint64[256]
    cpu_equalization_lut(hist, n)     -> (cdf uint64[256], lut uint8[256])
    cpu_histogram_equalization(img)   -> uint8 image
    cpu_gaussian5x5(img)              -> uint8 image   (direct 5x5, 25 MAC/px)
    cpu_gaussian_separable(img)       -> uint8 image   (row + column, 10 MAC/px)
    cpu_sobel(img)                    -> uint8 edge map
    run_cpu_pipeline(img, order)      -> dict of stage outputs
"""

import numpy as np
from numba import njit

from .config import (NUM_BINS, GAUSS_1D, GAUSS_2D, GAUSS_SHIFT, GAUSS_ROUND,
                     DEFAULT_ORDER, VALID_STAGES)


# =============================================================================
# Input validation (pure Python, runs once per call - not part of the timing
# of the numerical loops but included in the timed wrapper for fairness)
# =============================================================================
def validate_image(img):
    """Check that `img` is a non-empty, 2-D, uint8 array; return it C-contiguous."""
    if not isinstance(img, np.ndarray):
        raise TypeError("image must be a numpy array")
    if img.ndim != 2:
        raise ValueError(f"image must be 2-D (grayscale), got shape {img.shape}")
    if img.size == 0:
        raise ValueError("image is empty")
    if img.dtype != np.uint8:
        raise TypeError(f"image must be uint8 (8-bit grayscale), got {img.dtype}")
    return np.ascontiguousarray(img)


# =============================================================================
# 1. Histogram
# =============================================================================
@njit(cache=True)
def _histogram_kernel(img):
    hist = np.zeros(NUM_BINS, dtype=np.uint64)
    h, w = img.shape
    for y in range(h):                 # visit every pixel once, row by row
        for x in range(w):
            hist[img[y, x]] += 1
    return hist


def cpu_histogram(img):
    """256-bin histogram. Invariant: hist.sum() == number of pixels."""
    img = validate_image(img)
    return _histogram_kernel(img)


# =============================================================================
# 2. Histogram equalisation:  histogram -> CDF -> LUT -> mapping
# =============================================================================
@njit(cache=True)
def _equalization_lut_kernel(hist, n_pixels):
    # (a) Cumulative distribution function by a sequential running sum.
    cdf = np.zeros(NUM_BINS, dtype=np.uint64)
    running = np.uint64(0)
    for v in range(NUM_BINS):
        running += hist[v]
        cdf[v] = running

    # (b) cdf_min = CDF of the darkest intensity that actually occurs.
    cdf_min = np.uint64(0)
    for v in range(NUM_BINS):
        if hist[v] > 0:
            cdf_min = cdf[v]
            break

    # (c) Look-up table with exact integer round-half-up:
    #     lut[v] = round((cdf[v] - cdf_min) * 255 / (N - cdf_min))
    lut = np.zeros(NUM_BINS, dtype=np.uint8)
    denom = np.uint64(n_pixels) - cdf_min
    for v in range(NUM_BINS):
        if denom == 0:
            lut[v] = v                       # constant image -> identity
        else:
            num = (cdf[v] - cdf_min) if cdf[v] > cdf_min else np.uint64(0)
            num = num * np.uint64(255)
            lut[v] = (num + denom // np.uint64(2)) // denom
    return cdf, lut


@njit(cache=True)
def _apply_lut_kernel(img, lut):
    h, w = img.shape
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = lut[img[y, x]]
    return out


def cpu_equalization_lut(hist, n_pixels):
    """Return (cdf, lut) for a 256-bin histogram of an image with n_pixels."""
    hist = np.asarray(hist, dtype=np.uint64)
    if hist.shape != (NUM_BINS,):
        raise ValueError("histogram must have 256 bins")
    if int(hist.sum()) != int(n_pixels) or n_pixels <= 0:
        raise ValueError("histogram does not sum to the pixel count")
    return _equalization_lut_kernel(hist, np.uint64(n_pixels))


def cpu_histogram_equalization(img, return_lut=False):
    img = validate_image(img)
    hist = _histogram_kernel(img)
    cdf, lut = _equalization_lut_kernel(hist, np.uint64(img.size))
    out = _apply_lut_kernel(img, lut)
    return (out, hist, cdf, lut) if return_lut else out


# =============================================================================
# 3. Gaussian denoising (normalised 5x5 binomial kernel, clamp-to-edge)
# =============================================================================
@njit(cache=True)
def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


@njit(cache=True)
def _gaussian5x5_kernel(img, k2d):
    h, w = img.shape
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            acc = 0
            for i in range(-2, 3):                       # 5 kernel rows
                yy = _clamp(y + i, 0, h - 1)             # replicate border
                for j in range(-2, 3):                   # 5 kernel columns
                    xx = _clamp(x + j, 0, w - 1)
                    acc += k2d[i + 2, j + 2] * np.int32(img[yy, xx])
            out[y, x] = (acc + GAUSS_ROUND) >> GAUSS_SHIFT   # /256, rounded
    return out


@njit(cache=True)
def _gaussian_separable_kernel(img, k1d):
    h, w = img.shape
    tmp = np.empty((h, w), dtype=np.uint16)   # un-normalised row sums <= 4080
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):                        # pass 1: horizontal
        for x in range(w):
            acc = 0
            for j in range(-2, 3):
                acc += k1d[j + 2] * np.int32(img[y, _clamp(x + j, 0, w - 1)])
            tmp[y, x] = acc
    for y in range(h):                        # pass 2: vertical
        for x in range(w):
            acc = 0
            for i in range(-2, 3):
                acc += k1d[i + 2] * np.int32(tmp[_clamp(y + i, 0, h - 1), x])
            out[y, x] = (acc + GAUSS_ROUND) >> GAUSS_SHIFT
    return out


def cpu_gaussian5x5(img):
    """Direct 5x5 Gaussian convolution: 25 multiply-adds per pixel."""
    return _gaussian5x5_kernel(validate_image(img), GAUSS_2D)


def cpu_gaussian_separable(img):
    """Separable Gaussian (row pass + column pass): 10 multiply-adds per pixel.
    Bit-identical to cpu_gaussian5x5 because normalisation happens once."""
    return _gaussian_separable_kernel(validate_image(img), GAUSS_1D)


# =============================================================================
# 4. Sobel edge detection
# =============================================================================
@njit(cache=True)
def _sobel_kernel(img):
    h, w = img.shape
    m2 = np.empty((h, w), dtype=np.uint32)
    max_m2 = np.uint32(0)
    # Pass 1: integer gradients and squared magnitude, track the maximum.
    for y in range(h):
        ym = _clamp(y - 1, 0, h - 1)
        yp = _clamp(y + 1, 0, h - 1)
        for x in range(w):
            xm = _clamp(x - 1, 0, w - 1)
            xp = _clamp(x + 1, 0, w - 1)
            p00 = np.int32(img[ym, xm]); p01 = np.int32(img[ym, x]); p02 = np.int32(img[ym, xp])
            p10 = np.int32(img[y, xm]);                              p12 = np.int32(img[y, xp])
            p20 = np.int32(img[yp, xm]); p21 = np.int32(img[yp, x]); p22 = np.int32(img[yp, xp])
            gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20)
            gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02)
            v = np.uint32(gx * gx + gy * gy)
            m2[y, x] = v
            if v > max_m2:
                max_m2 = v
    # Pass 2: normalise |G| to 0..255 in float32 (same operation order as GPU).
    out = np.zeros((h, w), dtype=np.uint8)
    if max_m2 == 0:
        return out
    denom = np.sqrt(np.float32(max_m2))
    for y in range(h):
        for x in range(w):
            scaled = (np.float32(255.0) * np.sqrt(np.float32(m2[y, x]))) / denom
            out[y, x] = np.uint8(scaled + np.float32(0.5))
    return out


def cpu_sobel(img):
    """Sobel gradient magnitude, normalised so the strongest edge = 255."""
    return _sobel_kernel(validate_image(img))


# =============================================================================
# 5. Complete sequential pipeline
# =============================================================================
CPU_STAGE_FUNCTIONS = {
    "equalize": cpu_histogram_equalization,
    "gaussian": cpu_gaussian5x5,
    "sobel": cpu_sobel,
}


def check_order(order):
    order = tuple(order)
    if not order or any(s not in VALID_STAGES for s in order):
        raise ValueError(f"order must be a non-empty sequence of {VALID_STAGES}, got {order}")
    return order


def run_cpu_pipeline(img, order=DEFAULT_ORDER):
    """Apply the stages in `order` sequentially. Returns {stage_name: output}
    (outputs in application order) plus 'final'."""
    order = check_order(order)
    current = validate_image(img)
    outputs = {}
    for stage in order:
        current = CPU_STAGE_FUNCTIONS[stage](current)
        outputs[stage] = current
    outputs["final"] = current
    return outputs


def warmup_cpu():
    """Trigger Numba JIT compilation so that compile time never pollutes timing."""
    tiny = (np.arange(64, dtype=np.uint8) * 3).reshape(8, 8)
    cpu_histogram_equalization(tiny)
    cpu_gaussian5x5(tiny)
    cpu_gaussian_separable(tiny)
    cpu_sobel(tiny)
