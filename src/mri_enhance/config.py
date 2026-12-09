"""
config.py - Project-wide constants for the Team 12 MRI enhancement pipeline.

Every numerical constant shared by the CPU reference and the CUDA kernels is
defined here once, so both implementations provably use the same algorithm.
The CUDA kernels hard-code the same values in __constant__ memory; the unit
tests check that the two copies agree.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Team / course metadata (used by the notebook, figures and presentation)
# ----------------------------------------------------------------------------
TEAM_NUMBER = 12
PROJECT_TITLE = (
    "CUDA-Accelerated MRI Image Enhancement Pipeline Using Histogram "
    "Equalization, Gaussian Denoising, and Sobel Edge Detection"
)
SHORT_TITLE = "Team 12 - CUDA-Accelerated MRI Image Enhancement Pipeline"
COURSE = "SBE 4030 - Applied Parallel Computing in Medical Fields"
INSTITUTION = "Cairo University - Faculty of Engineering"
TEAM_MEMBERS = [
    "Ahmed Salah Gioshi Elshenawy",
    "Ahmed Wael Shenif Mahmoud",
    "Ahmed Hashem Ahmed Saleh",
    "Mohamed El Sayed Abdelaziz El Sayed",
    "Abdullah Mohamed Khalifa Mansour",
]

# ----------------------------------------------------------------------------
# Image representation
# ----------------------------------------------------------------------------
NUM_BINS = 256  # 8-bit grayscale -> 256 intensity levels (0..255)

# ----------------------------------------------------------------------------
# Gaussian denoising: normalised 5x5 binomial Gaussian kernel
# ----------------------------------------------------------------------------
# The 1-D binomial row [1 4 6 4 1] / 16 is the discrete Gaussian with
# variance n/4 = 1 (n = 4), i.e. sigma = 1.0 pixel. Its outer product with
# itself is the classic 5x5 Gaussian kernel whose integer weights sum to 256.
# Integer weights let the CPU and GPU produce *bit-identical* results:
#     out = (sum_{i,j} w[i][j] * in[y+i][x+j] + 128) >> 8   (round-half-up /256)
GAUSS_RADIUS = 2
GAUSS_1D = np.array([1, 4, 6, 4, 1], dtype=np.int32)
GAUSS_2D = np.outer(GAUSS_1D, GAUSS_1D).astype(np.int32)  # sums to 256
GAUSS_SHIFT = 8                         # divide by 2^8 = 256
GAUSS_ROUND = 1 << (GAUSS_SHIFT - 1)    # +128 => round to nearest

# ----------------------------------------------------------------------------
# Sobel edge detection: standard 3x3 operators (applied as correlation)
# ----------------------------------------------------------------------------
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.int32)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.int32)

# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
# Default order follows the project title. Every stage maps uint8 -> uint8, so
# the order is configurable (see run_*_pipeline(order=...)).
DEFAULT_ORDER = ("equalize", "gaussian", "sobel")
VALID_STAGES = ("equalize", "gaussian", "sobel")

# ----------------------------------------------------------------------------
# CUDA launch configuration defaults
# ----------------------------------------------------------------------------
DEFAULT_BLOCK_2D = (16, 16)   # threads per block for 2-D image kernels
DEFAULT_BLOCK_1D = 256        # threads per block for 1-D (flattened) kernels
BLOCK_CONFIGS = [(8, 8), (16, 16), (32, 8), (32, 32)]  # tuning sweep
GAUSSIAN_VARIANTS = ("global", "shared", "separable")
HISTOGRAM_VARIANTS = ("global_atomic", "shared_privatized")

# ----------------------------------------------------------------------------
# Benchmark defaults
# ----------------------------------------------------------------------------
BENCH_SIZES = [256, 512, 1024, 2048, 4096]
CPU_REPEATS = 7
GPU_REPEATS = 50
WARMUP = 3
