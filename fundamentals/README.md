# Fundamentals

Fifteen short implementations of basic image and signal processing operations. Each script runs on its own and saves its figure to `results/fundamentals/`.

```bash
cd fundamentals
python edge_detection.py
```

The test images are `data/astronaut.png` and `data/camera.png`, both 512×512.

| Group | Scripts |
|---|---|
| [Edges and corners](#edges-and-corners) | `edge_detection.py`, `harris_corner_detection.py` |
| [1D filters](#1d-filters) | `edge_filter_1d.py`, `smoothing_filter_1d.py`, `bilateral_filter_1d.py`, `matched_filter.py` |
| [Frequency domain](#frequency-domain) | `fourier_image_fusion.py`, `wiener_deblurring.py` |
| [Geometry](#geometry) | `affine_transform.py`, `bilinear_interpolation.py` |
| [Intensity and morphology](#intensity-and-morphology) | `gamma_correction.py`, `morphology.py` |
| [Metrics and linear algebra](#metrics-and-linear-algebra) | `image_quality_metrics.py`, `pca_svd.py`, `gram_schmidt.py` |

## Edges and corners

### Edge detection

`edge_detection.py` convolves the image with Sobel kernels in four directions (horizontal, vertical, 45°, and 135°) and with a 3×3 Laplacian kernel.

- A Sobel kernel responds to intensity changes across one direction, so each output shows edges of one orientation.
- The Laplacian responds to changes in every direction at once.

![The camera image and its responses to four Sobel kernels and a Laplacian kernel](../results/fundamentals/edge_detection.png)

### Harris corner detection

`harris_corner_detection.py` finds points where the intensity changes in two directions.

1. Compute the gradients `Ix` and `Iy` by central differences.
2. Smooth `Ix²`, `Iy²`, and `Ix·Iy` with a 21×21 Gaussian window to get `A`, `B`, and `C`.
3. Compute the response `R = (A·B − C²) − k·(A + B)²` with `k = 0.04`.
4. Keep the pixels where `R` is above 1% of its maximum and is the largest value in its 3×3 neighborhood.

The detector finds 340 corners on the camera image.

![The camera image, and the same image with 340 detected corners marked in yellow](../results/fundamentals/harris_corner_detection.png)

## 1D filters

### Edge filter

`edge_filter_1d.py` detects the edges of a noisy rectangular signal with the odd filter `h[n] = C · sgn(n) · exp(−σ|n|)` for `|n| ≤ 10`.

- A small σ gives a wide filter. It averages over many samples, so it is robust to noise, but each edge becomes a broad peak.
- A large σ gives a narrow filter. It locates edges precisely, but it amplifies noise.

The rows of the figure use σ = 0.1 and σ = 8. The columns use noise amplitudes 0.1 and 0.5.

This is the step-edge filter that the segmentation pipeline applies along rows and columns in stages 2 and 3.

![A noisy rectangular signal and the edge filter output for two filter widths and two noise levels](../results/fundamentals/edge_filter_1d.png)

### Smoothing filter

`smoothing_filter_1d.py` smooths a noisy ramp with the even filter `h[n] = exp(−σ|n|)`, normalized to sum to 1, for `|n| ≤ 20`.

- With σ = 0.1 the filter is wide. It removes the noise, and it bends the two ends of the ramp because the window runs past the signal.
- With σ = 5 the filter is nearly an impulse, so the output follows the noisy input.

![A noisy ramp and its smoothed version for two filter widths and two noise levels](../results/fundamentals/smoothing_filter_1d.png)

### Bilateral filter

`bilateral_filter_1d.py` averages each sample with its neighbors, weighted by both distance and difference in value:

```
w[n, m] = exp(−k1 · (m − n)²) · exp(−k2 · (y[n] − y[m])²)
```

Samples on the other side of an edge differ a lot in value and receive almost no weight. The filter therefore removes noise on the flat parts and leaves the step sharp, which a plain smoothing filter cannot do.

![A noisy step, the bilateral filter output, and the clean step](../results/fundamentals/bilateral_filter_1d.png)

### Matched filter

`matched_filter.py` measures how closely a signal matches a ramp pattern. Both the signal and the pattern have their means removed, and the correlation is divided by the product of their norms, so the output lies between −1 and 1. Each test signal is as long as the pattern, so only the center sample has a full window and the output is nonzero only there.

| Signal | Output at the center |
|---|---|
| Ramp | 1 (same shape) |
| Inverse ramp | −1 (opposite shape) |
| Sine | 0.10 (weak match) |
| Step | 0 (a constant has no shape after its mean is removed) |

![Four test signals on the left and their matched filter outputs on the right](../results/fundamentals/matched_filter.png)

## Frequency domain

### Fourier image fusion

`fourier_image_fusion.py` builds one image from two.

1. Take the 2D FFT of both images.
2. Keep the low frequencies of image A and the high frequencies of image B. The cutoff is `min(M, N) / 30`.
3. Add the two spectra and take the inverse FFT.

The result has the coarse shapes and shading of image A and the edges and fine detail of image B.

![The astronaut image, the camera image, and their fusion](../results/fundamentals/fourier_image_fusion.png)

### Wiener deblurring

`wiener_deblurring.py` blurs an image with a 21×21 Gaussian-like kernel, adds noise, and restores it in the frequency domain with the equalizer

```
H = conj(K) / (|K|² + C)
```

where `K` is the FFT of the blur kernel.

- A small `C` (0.001) inverts the blur almost exactly. It works at low noise and amplifies noise badly at high noise.
- A large `C` (0.2) suppresses the noise and leaves the image blurrier.

The top row shows the original and the two degraded images. The middle and bottom rows show the restorations at low and high noise for `C = 0.001` and `C = 0.2`.

![The original image, two blurred and noisy versions, and four restorations](../results/fundamentals/wiener_deblurring.png)

## Geometry

### Affine transform

`affine_transform.py` rotates the image by 30° clockwise and shears it with the matrix `[[1, 0], [0.3, 1]]`, both about the image center.

It uses inverse mapping: for each output pixel, it computes the source position `A⁻¹(p − c) + c` and reads the value there by bilinear interpolation. This leaves no holes in the output, which forward mapping would.

![The camera image, rotated by 30 degrees, and sheared](../results/fundamentals/affine_transform.png)

### Bilinear interpolation

`bilinear_interpolation.py` enlarges the image by 1.5 in height and 1.6 in width, from 512×512 to 768×819. Each output pixel is a weighted average of the four nearest input pixels.

![The camera image at its original size and enlarged](../results/fundamentals/bilinear_interpolation.png)

## Intensity and morphology

### Gamma correction

`gamma_correction.py` converts the image to YCbCr and applies a power law to the luminance only:

```
Y' = 255 · (Y / 255)^γ
```

- γ = 1/5 lightens the image.
- γ = 5 darkens it.

Cb and Cr are unchanged, so the hues stay the same.

![The astronaut image, lightened, and darkened](../results/fundamentals/gamma_correction.png)

### Morphology

`morphology.py` applies the four basic morphological operations with a 3×3 structuring element, 8 times each.

| Operation | Effect |
|---|---|
| Erosion | Each pixel takes the minimum of its neighborhood, so dark regions grow |
| Dilation | Each pixel takes the maximum of its neighborhood, so bright regions grow |
| Opening | Erosion and then dilation, which removes small bright details |
| Closing | Dilation and then erosion, which removes small dark details |

![The camera image after erosion, dilation, opening, and closing](../results/fundamentals/morphology.png)

## Metrics and linear algebra

### Image quality metrics

`image_quality_metrics.py` compares `camera.png` with a copy that has Gaussian noise of standard deviation 10 added.

| Metric | Definition | Result |
|---|---|---|
| PSNR | `10 · log10(255² / MSE)` | 28.23 dB |
| NRMSE | `sqrt(Σ(y − x)² / Σx²)` | 0.0666 |
| SSIM | Similarity of the means, variances, and covariance of the two images, computed over the whole image | 0.9913 |

![The reference image and the noisy copy with its three metric values](../results/fundamentals/image_quality_metrics.png)

### PCA by SVD

`pca_svd.py` centers a 6×3 data matrix, takes its singular value decomposition, and projects the six points onto the first two principal components.

The singular values are 8.81, 2.44, and 0.07. The third is close to zero, so the data lie almost in a plane and the 2D projection loses very little. The script also prints the rank-1 approximation built from the first singular triplet.

![Six data points projected onto the first two principal components](../results/fundamentals/pca_svd.png)

### Gram-Schmidt orthonormalization

`gram_schmidt.py` takes the vectors 1, n, n², n³, and n⁴ sampled at n = 0 to 10 and makes them orthonormal with the modified Gram-Schmidt procedure. It checks the result by printing `QᵀQ`, which equals the identity matrix.

The result is a discrete orthonormal polynomial basis: vector `q_k` is a polynomial of degree k and crosses zero k times.

![Five orthonormal polynomial vectors of degree 0 to 4 on the grid n = 0 to 10](../results/fundamentals/gram_schmidt.png)
