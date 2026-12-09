"""Team 12 - CUDA-Accelerated MRI Image Enhancement Pipeline.

Sequential CPU reference (cpu_reference) and CUDA-parallel implementation
(cuda_pipeline + kernels/*.cu) of histogram equalisation, 5x5 Gaussian
denoising and Sobel edge detection for 8-bit brain MRI slices.
"""
__version__ = "1.0.0"
