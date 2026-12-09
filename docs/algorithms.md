# Algorithms

Images are 8-bit, `I(x, y) ∈ {0..255}`, width W, height H, N = W·H. Storage is row-major: pixel (x, y) is at `y*W + x`.

## 1. Histogram
`h(v) = #{pixels with I = v}`, 256 bins, invariant `Σ h = N`.
* **Sequential:** one pass, `hist[img[y,x]] += 1`, O(N).
* **Parallel:** one thread per pixel (or a grid-stride loop) with `atomicAdd`. A **global-memory** version and a **shared-memory privatised** version (per-block histogram, merged with ≤ 256 global atomics) are compared.

## 2. Histogram equalization
```
cdf(v)  = Σ_{u ≤ v} h(u)
cdf_min = cdf of the darkest grey level present
lut(v)  = ((cdf(v) − cdf_min)·255 + ⌊d/2⌋) div d,   d = N − cdf_min     (exact integer rounding)
out     = lut[in]
```
* Constant image (d = 0): identity mapping.
* Grey levels below the minimum present map to 0 (they never occur).
* **Parallel:** CDF via a **Hillis–Steele inclusive scan** (log₂256 = 8 steps, double-buffered shared memory) in one 256-thread block. `cdf_min` is published by the unique thread with `h > 0` and `cdf[t−1] = 0`. The mapping is a parallel map with the LUT in shared memory.

## 3. Gaussian denoising (5×5)
`g = [1 4 6 4 1]/16` (binomial, variance n/4 = 1 → σ = 1 px), `G = gᵀg` with integer weights summing to 256 (normalised).
```
out(x,y) = ( Σ_{i,j=-2..2} 256·G[i][j] · I(clamp(x+j), clamp(y+i)) + 128 ) >> 8
```
* **Boundary:** clamp-to-edge (replicate), identical in every implementation.
* **Direct:** 25 multiply-adds per pixel.
* **Separable:** row pass into un-normalised uint16 (≤ 4080), then a column pass, then `(acc+128) >> 8`. That is 10 multiply-adds per pixel plus a W·H·2-byte intermediate, and the result is bit-identical to the direct filter because normalisation happens once.

## 4. Sobel edge detection
```
Gx = [-1 0 1; -2 0 2; -1 0 1] ⋆ I     Gy = [-1 -2 -1; 0 0 0; 1 2 1] ⋆ I      (correlation)
m2 = Gx² + Gy²   (exact int, ≤ 2·1020²)
out = (uint8)( (255·√m2) / √max(m2) + 0.5 )     (IEEE float32, same operation order on CPU and GPU)
```
* Boundary: clamp-to-edge. A flat image (max = 0) gives an all-zero output.
* **Parallel:** stencil per pixel, plus an image-wide **max reduction** (warp shuffle → shared memory → one `atomicMax` per block), then a normalisation map.

## 5. Pipeline order and noise
Every stage maps uint8 → uint8, so the order is configurable. HE stretches the frequently occurring dark-background levels, so it amplifies background noise. The project measures *HE → Gaussian → Sobel* against *Gaussian → HE → Sobel* on 3 IXI slices (`order_effect.csv`). On these slices HE → Gaussian left less background variation (std 21–26 vs 26–38) and a higher tissue/background edge ratio (1.6–3.9 vs 1.2–3.9). This is an observation on these slices, not a general rule.

## Complexity summary
| Operation | Sequential work | Parallel depth (ideal) |
|---|---|---|
| Histogram | O(N) | O(N / P + contention) |
| CDF scan | O(256) | O(log 256) = 8 steps |
| LUT map | O(N) | O(1) per thread |
| Gaussian direct / separable | 25N / 10N MAC | O(1) per thread |
| Sobel | ≈ 12N + max over N | O(1) + O(log blockDim) reduction |
