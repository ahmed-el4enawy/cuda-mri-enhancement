"""Shared pytest fixtures for the Team 12 test-suite.

CPU tests always run. GPU tests use the `gpu` fixture, which skips them
(with the reason) when no CUDA backend (PyCUDA or CuPy) is available.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore", message="CUDA path could not be detected")


@pytest.fixture(scope="session")
def gpu():
    try:
        from mri_enhance.cuda_pipeline import CudaEnhancer
        return CudaEnhancer()
    except Exception as exc:  # no GPU / no driver / no backend
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _test_images():
    from mri_enhance.validation import synthetic_phantom
    rng = np.random.default_rng(2026)
    imgs = {
        "tiny_1x1": np.array([[77]], np.uint8),
        "small_5x3": rng.integers(0, 256, (5, 3), dtype=np.uint8),
        "random_64": rng.integers(0, 256, (64, 64), dtype=np.uint8),
        "non_square_123x457": rng.integers(0, 256, (123, 457), dtype=np.uint8),
        "not_block_multiple_257x255": rng.integers(0, 256, (257, 255), dtype=np.uint8),
        "constant_128": np.full((100, 70), 128, np.uint8),
        "constant_0": np.zeros((40, 40), np.uint8),
        "low_contrast": rng.integers(100, 116, (128, 128), dtype=np.uint8),
        "high_contrast": (rng.integers(0, 2, (128, 128)) * 255).astype(np.uint8),
        "noisy_phantom": synthetic_phantom(200, 160, rng),
        "sharp_step": np.hstack([np.zeros((50, 25), np.uint8), np.full((50, 25), 255, np.uint8)]),
        "large_1024": rng.integers(0, 256, (1024, 1024), dtype=np.uint8),
    }
    sample_dir = os.path.join(ROOT, "data", "samples")
    if os.path.isdir(sample_dir):
        from mri_enhance.data import load_samples
        for stem, img, _ in load_samples(sample_dir)[:1]:
            imgs["ixi_" + stem] = img
    return imgs


TEST_IMAGES = _test_images()


@pytest.fixture(params=sorted(TEST_IMAGES), ids=sorted(TEST_IMAGES))
def image(request):
    return TEST_IMAGES[request.param]
