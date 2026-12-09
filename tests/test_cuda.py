"""CUDA kernels vs the sequential CPU reference.

All operations use integer arithmetic (and IEEE-exact float32 for the Sobel
normalisation), so the expected agreement is EXACT: max |CPU - GPU| = 0.
Every kernel is tested on every image of conftest.TEST_IMAGES (small, large,
non-square, sizes not divisible by the block, constant, low/high contrast,
noisy, sharp step, real IXI slice) and every block configuration.
"""
import numpy as np
import pytest

from mri_enhance.config import BLOCK_CONFIGS, GAUSSIAN_VARIANTS, HISTOGRAM_VARIANTS
from mri_enhance.cpu_reference import (cpu_histogram, cpu_histogram_equalization,
                                       cpu_gaussian5x5, cpu_sobel, run_cpu_pipeline)
from mri_enhance.metrics import compare_images
from mri_enhance.gpu_backend import theoretical_occupancy


@pytest.mark.parametrize("variant", HISTOGRAM_VARIANTS)
def test_histogram(gpu, image, variant):
    h = gpu.histogram(image, variant)
    assert h.sum() == image.size
    assert np.array_equal(h, cpu_histogram(image))


def test_equalization(gpu, image):
    out, hist, cdf, lut = gpu.histogram_equalization(image, return_lut=True)
    ref_out, ref_hist, ref_cdf, ref_lut = cpu_histogram_equalization(image, return_lut=True)
    assert np.array_equal(hist, ref_hist)
    assert np.array_equal(cdf, ref_cdf)            # parallel scan == sequential sum
    assert np.array_equal(lut, ref_lut)
    assert compare_images(ref_out, out)["exact"]


@pytest.mark.parametrize("variant", GAUSSIAN_VARIANTS)
@pytest.mark.parametrize("block", BLOCK_CONFIGS, ids=lambda b: f"{b[0]}x{b[1]}")
def test_gaussian(gpu, image, variant, block):
    m = compare_images(cpu_gaussian5x5(image), gpu.gaussian(image, variant, block))
    assert m["exact"], m


@pytest.mark.parametrize("block", BLOCK_CONFIGS, ids=lambda b: f"{b[0]}x{b[1]}")
def test_sobel(gpu, image, block):
    m = compare_images(cpu_sobel(image), gpu.sobel(image, block))
    assert m["exact"], m


def test_sobel_rejects_partial_warps(gpu):
    with pytest.raises(ValueError):
        gpu.sobel(np.zeros((8, 8), np.uint8), block=(5, 5))


@pytest.mark.parametrize("order", [("equalize", "gaussian", "sobel"),
                                   ("gaussian", "equalize", "sobel"),
                                   ("equalize", "gaussian")])
@pytest.mark.parametrize("gvar", GAUSSIAN_VARIANTS)
def test_pipeline(gpu, image, order, gvar):
    outs, t = gpu.run_pipeline(image, order, gaussian_variant=gvar)
    ref = run_cpu_pipeline(image, order)
    for stage in order:
        assert np.array_equal(outs[stage], ref[stage]), stage
    assert np.array_equal(outs["final"], ref["final"])
    # timing sanity: every component is non-negative and the total covers them
    assert all(v >= 0 for v in t.values())
    assert t["gpu_total_ms"] + 1e-3 >= t["h2d_ms"] + t["d2h_ms"]


def test_repeated_runs_deterministic(gpu):
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (300, 300), dtype=np.uint8)
    first = gpu.run_pipeline(img)[0]["final"]
    for _ in range(5):                              # atomics must not cause drift
        assert np.array_equal(gpu.run_pipeline(img)[0]["final"], first)


def test_kernel_resources_reported(gpu):
    res = gpu.kernel_resources()
    assert {"gaussian5x5_shared", "sobel_magnitude", "equalization_build_lut"} <= set(res)
    occ, blocks, limiter = theoretical_occupancy(gpu.info, 256, 32, 1024)
    assert 0 < occ <= 1 and blocks >= 1
