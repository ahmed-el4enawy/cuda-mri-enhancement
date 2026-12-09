"""CPU sequential reference vs INDEPENDENT implementations (NumPy / SciPy).

These tests establish that the sequential reference is itself correct, so
that "GPU == CPU" (tested in test_cuda.py) means "GPU is correct".
"""
import numpy as np
import pytest
from scipy import ndimage

from mri_enhance.config import GAUSS_2D, GAUSS_1D, SOBEL_X, SOBEL_Y
from mri_enhance.cpu_reference import (cpu_histogram, cpu_equalization_lut,
                                       cpu_histogram_equalization, cpu_gaussian5x5,
                                       cpu_gaussian_separable, cpu_sobel,
                                       run_cpu_pipeline, validate_image)


# ------------------------------------------------------------ independent refs
def np_histogram(img):
    return np.bincount(img.ravel(), minlength=256).astype(np.uint64)


def np_equalize(img):
    hist = np.bincount(img.ravel(), minlength=256).astype(np.int64)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(hist)[0][0]]
    n = img.size
    if n == cdf_min:
        return img.copy()
    num = np.clip(cdf - cdf_min, 0, None) * 255
    den = n - cdf_min
    lut = ((num + den // 2) // den).astype(np.uint8)
    return lut[img]


def scipy_gaussian(img):
    acc = ndimage.correlate(img.astype(np.int64), GAUSS_2D.astype(np.int64), mode="nearest")
    return ((acc + 128) >> 8).astype(np.uint8)


def scipy_sobel(img):
    f = img.astype(np.int64)
    gx = ndimage.correlate(f, SOBEL_X.astype(np.int64), mode="nearest")
    gy = ndimage.correlate(f, SOBEL_Y.astype(np.int64), mode="nearest")
    m2 = (gx * gx + gy * gy).astype(np.float32)
    mx = m2.max()
    if mx == 0:
        return np.zeros_like(img)
    scaled = (np.float32(255.0) * np.sqrt(m2)) / np.sqrt(np.float32(mx))
    return (scaled + np.float32(0.5)).astype(np.uint8)


# --------------------------------------------------------------------- tests
def test_kernel_constants():
    assert GAUSS_2D.sum() == 256
    assert np.array_equal(GAUSS_2D, np.outer(GAUSS_1D, GAUSS_1D))
    assert SOBEL_X.sum() == 0 and SOBEL_Y.sum() == 0
    assert np.array_equal(SOBEL_Y, SOBEL_X.T)


def test_histogram(image):
    h = cpu_histogram(image)
    assert h.sum() == image.size                   # every pixel counted once
    assert np.array_equal(h, np_histogram(image))


def test_equalization(image):
    out, hist, cdf, lut = cpu_histogram_equalization(image, return_lut=True)
    assert out.dtype == np.uint8 and out.shape == image.shape
    assert np.array_equal(out, np_equalize(image))
    assert cdf[-1] == image.size
    assert np.all(np.diff(lut.astype(int)[hist > 0]) >= 0)   # monotone mapping


def test_equalization_properties():
    rng = np.random.default_rng(1)
    low = rng.integers(100, 116, (64, 64), dtype=np.uint8)
    out = cpu_histogram_equalization(low)
    assert out.min() == 0 and out.max() == 255      # contrast stretched to full range
    const = np.full((10, 10), 42, np.uint8)
    assert np.array_equal(cpu_histogram_equalization(const), const)  # identity


def test_equalization_lut_validation():
    with pytest.raises(ValueError):
        cpu_equalization_lut(np.zeros(256), 10)       # sum != n
    with pytest.raises(ValueError):
        cpu_equalization_lut(np.zeros(10), 0)


def test_gaussian(image):
    ref = scipy_gaussian(image)
    assert np.array_equal(cpu_gaussian5x5(image), ref)
    assert np.array_equal(cpu_gaussian_separable(image), ref)


def test_gaussian_preserves_constant():
    c = np.full((33, 17), 200, np.uint8)
    assert np.array_equal(cpu_gaussian5x5(c), c)      # normalised kernel


def test_sobel(image):
    assert np.array_equal(cpu_sobel(image), scipy_sobel(image))


def test_sobel_flat_and_step():
    assert cpu_sobel(np.full((20, 20), 9, np.uint8)).max() == 0
    step = np.hstack([np.zeros((10, 10), np.uint8), np.full((10, 10), 255, np.uint8)])
    e = cpu_sobel(step)
    assert e[:, 9].min() == 255 and e[:, 10].min() == 255   # edge at the step
    assert e[:, :8].max() == 0 and e[:, 12:].max() == 0      # flat elsewhere


@pytest.mark.parametrize("order", [("equalize", "gaussian", "sobel"),
                                   ("gaussian", "equalize", "sobel"),
                                   ("gaussian",), ("sobel", "equalize")])
def test_pipeline_orders(order):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (61, 47), dtype=np.uint8)
    outs = run_cpu_pipeline(img, order)
    expected = img
    funcs = {"equalize": np_equalize, "gaussian": scipy_gaussian, "sobel": scipy_sobel}
    for st in order:
        expected = funcs[st](expected)
        assert np.array_equal(outs[st], expected)
    assert np.array_equal(outs["final"], expected)


@pytest.mark.parametrize("bad", [np.zeros((0, 5), np.uint8), np.zeros((4, 4), np.float32),
                                 np.zeros((2, 2, 3), np.uint8), [[1, 2]]])
def test_invalid_inputs(bad):
    with pytest.raises((ValueError, TypeError)):
        validate_image(bad)


def test_invalid_order():
    with pytest.raises(ValueError):
        run_cpu_pipeline(np.zeros((4, 4), np.uint8), ("blur",))
