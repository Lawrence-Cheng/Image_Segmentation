# Image Segmentation

A multi-stage superpixel-merging pipeline for image segmentation, three classical segmentation baselines, and 15 image and signal processing fundamentals, all implemented in Python.

This is my undergraduate research project at the Digital Image and Signal Processing Laboratory, National Taiwan University, advised by Prof. Jian-Jiun Ding.

![Pipeline overview](results/pipeline_overview.png)

The top row draws each stage's region boundaries on the input image. The bottom row paints every region with its mean color.

## Pipeline

The pipeline over-segments the image into superpixels and then merges adjacent regions in stages. Each stage uses a stricter or more specialized rule than the one before it.

| Stage | Script | Method |
|---|---|---|
| 1 | `stage1_superpixels.py` | K-means superpixels in (row, column, Y, Cb, Cr) space |
| 2 | `stage2_dissimilarity_merge.py` | Merge adjacent regions whose dissimilarity is below a fixed threshold |
| 3 | `stage3_adaptive_merge.py` | Merge again with a threshold that adapts to each pair of regions |
| 4a | `stage4_final_refinement.py` | Small-region cleanup and shading-aware mutual-best-neighbor merge |
| 4b | `stage4_rag_boundary_merge.py` | Alternative last stage: hierarchical merge on a region adjacency graph |

Stages 4a and 4b both start from the result of stage 3 and are two alternatives for the last step.

### Stage 1: superpixels

- **Seeding**: 500 random seeds, each moved to the lowest-gradient pixel in an 11×11 window so that seeds avoid edges.
- **Distance**: a weighted sum of squared spatial distance and squared differences in Y, Cb, and Cr.
- **Search window**: a pixel is compared only with centers within a fixed distance, which removes most of the distance computations.
- **Connected components**: each cluster is split into its connected components, so every region is spatially connected.

### Stages 2 and 3: dissimilarity-based merging

Two adjacent regions A and B are merged when their dissimilarity is below a threshold. The dissimilarity combines four terms:

```
D(A, B) = sqrt( color(A, B) + w2 * G_AB^alpha + w3 * L_AB^beta + w4 * |g_A^p - g_B^p| )
```

| Term | Meaning |
|---|---|
| `color(A, B)` | Difference of the mean Y, Cb, and Cr of the two regions, with Y weighted by `w1` |
| `G_AB` | Mean step-edge response along the shared boundary |
| `L_AB` | Mean ridge (Laplacian-like) response along the shared boundary |
| `g_A`, `g_B` | Mean gradient inside each region, a measure of texture |

The edge and ridge responses come from two separable 1D filters: an odd, exponentially decaying filter for step edges, and a zero-mean second-derivative-of-Gaussian filter for ridges.

Merging uses a union-find structure over the region adjacency list.

Stage 3 uses longer filters and scales the threshold for each pair:

| Condition | Effect on the threshold |
|---|---|
| The smaller region is small | Raised, so the pair merges more easily |
| The shared boundary is short relative to the regions' perimeters | Lowered, so the pair merges less easily |
| Both regions have a high gradient level | Raised, because both are likely the same texture |

### Stage 4a: final refinement

- **Small-region cleanup**: a small region is merged into its most similar neighbor unless a strong boundary separates them.
- **Mutual best neighbor merge**: region A is merged with B only if B is A's most similar neighbor and A is B's. Luminance is weighted weakly, so regions that differ only by smooth shading can merge.

### Stage 4b: RAG boundary merge

A region adjacency graph is built with scikit-image, with each edge weighted by the mean Sobel edge strength along the shared boundary. Regions are merged hierarchically while the boundary weight is below a threshold.

## Results

Measured on `data/astronaut.png` (512×512).

| Stage | Regions | Regions of 20 pixels or more | Regions under 20 pixels | Runtime |
|---|---|---|---|---|
| 1. Superpixels | 7,964 | 871 | 7,093 | 2,049 s |
| 2. Dissimilarity merge | 7,634 | 681 | 6,953 | 491 s |
| 3. Adaptive merge | 6,999 | 595 | 6,404 | 3.7 s |
| 4a. Final refinement | 6,317 | 513 | 5,804 | 6.1 s |
| 4b. RAG boundary merge | 6,262 | 500 | 5,762 | 1.9 s |

- The merge stages reduce the regions of 20 pixels or more from 871 to 513 with stage 4a (41% fewer) or to 500 with stage 4b (43% fewer). The overview figure shows that the main object outlines are kept.
- Most regions are fragments of a few pixels. They appear when the connected component step splits the 500 clusters, mainly in textured areas such as hair and the suit.
- Runtimes were measured on a MacBook Air while other jobs were running. Stages 1 and 2 are slow because they loop over pixels in pure Python.

## Baselines

Three classical methods, implemented from scratch for comparison.

| Script | Method | Runtime |
|---|---|---|
| `baseline_fast_segmentation_gray.py`, `baseline_fast_segmentation_rgb.py` | One-pass region growing: each pixel joins the region above or to its left if it is close to that region's mean, with union-find merging and small-region removal | 5.6 s, 7.6 s |
| `baseline_kmeans.py` | K-means with K = 20 in (row, column, Y, Cb, Cr) space | 183 s |
| `baseline_watershed.py` | Watershed by flooding quantized gradient levels | 4.0 s |

**Fast segmentation (RGB)**

![Fast segmentation](results/baseline_fast_segmentation_rgb.png)

**K-means (K = 20)**

![K-means](results/baseline_kmeans.png)

**Watershed**

![Watershed](results/baseline_watershed.png)

## Fundamentals

Short implementations of basic image and signal processing operations, in `fundamentals/`. Each script runs on its own and saves its figure to `results/fundamentals/`.

### Edges, corners, and filtering

| Script | Content |
|---|---|
| `edge_detection.py` | Sobel filters in four directions and a Laplacian filter |
| `harris_corner_detection.py` | Harris corner detector with a Gaussian window and non-maximum suppression |
| `edge_filter_1d.py` | 1D edge detection with an odd, exponentially decaying filter, at two filter widths and two noise levels |
| `smoothing_filter_1d.py` | 1D smoothing with an exponentially decaying filter, at two filter widths and two noise levels |
| `bilateral_filter_1d.py` | 1D bilateral filter that removes noise and keeps a step edge sharp |
| `matched_filter.py` | Normalized matched filter that detects a ramp pattern among ramp, inverse ramp, sine, and step signals |

The filter in `edge_filter_1d.py` is the step-edge filter that the segmentation pipeline applies along rows and columns in stages 2 and 3.

### Frequency domain

| Script | Content |
|---|---|
| `fourier_image_fusion.py` | Combines the low frequencies of one image with the high frequencies of another in the Fourier domain |
| `wiener_deblurring.py` | Restores a blurred, noisy image with a frequency-domain Wiener equalizer at two noise levels |

### Geometry, intensity, and morphology

| Script | Content |
|---|---|
| `affine_transform.py` | Rotation and shear by inverse mapping with bilinear interpolation |
| `bilinear_interpolation.py` | Image resizing by bilinear interpolation |
| `gamma_correction.py` | Lightening and darkening by a power law on the Y channel in YCbCr, with color kept unchanged |
| `morphology.py` | Erosion, dilation, opening, and closing with a 3×3 structuring element |

### Metrics and linear algebra

| Script | Content |
|---|---|
| `image_quality_metrics.py` | PSNR, NRMSE, and SSIM between an image and a distorted copy |
| `pca_svd.py` | Principal component analysis and a rank-1 approximation through the singular value decomposition |
| `gram_schmidt.py` | Modified Gram-Schmidt orthonormalization of the polynomials 1, n, ..., n⁴ on a discrete grid |

**Fourier image fusion**

![Fourier image fusion](results/fundamentals/fourier_image_fusion.png)

**Harris corner detection**

![Harris corner detection](results/fundamentals/harris_corner_detection.png)

**Affine transform**

![Rotation by 30 degrees and shear of the camera image](results/fundamentals/affine_transform.png)

**1D bilateral filter**

![A noisy step signal, the bilateral filter output, and the clean step](results/fundamentals/bilateral_filter_1d.png)

## Run

```bash
pip install -r requirements.txt
```

Run the pipeline stages in order from the `segmentation/` folder:

```bash
cd segmentation
python stage1_superpixels.py
python stage2_dissimilarity_merge.py
python stage3_adaptive_merge.py
python stage4_final_refinement.py
python stage4_rag_boundary_merge.py
python ../tools/make_overview.py
```

- Every stage saves its label map to `outputs/` and its figure to `results/`. The next stage reads the label map of the stage before it.
- Stage 1 and the baselines read `data/astronaut.png` by default. Pass another image as the first argument, for example `python stage1_superpixels.py path/to/image.png`.
- Each baseline and each script in `fundamentals/` runs on its own.

## Repository layout

| Path | Contents |
|---|---|
| `segmentation/` | The pipeline stages and the three baselines |
| `segmentation/experiments/` | Earlier merge rules: color only, color plus boundary edges, and a single-script version |
| `fundamentals/` | Image processing fundamentals |
| `tools/make_overview.py` | Draws the overview figure and prints the region statistics |
| `data/` | Test images |
| `results/` | Output figures |

## Limitations

- The final segmentation still contains thousands of very small regions. Removing them right after stage 1 would give the merge stages a cleaner starting point.
- There is no quantitative evaluation against ground truth yet. Boundary recall and undersegmentation error on a labeled dataset such as BSDS500 would be the next step.
- The thresholds and weights were tuned by hand on a small number of images.
- The pixel loops are written in pure Python and are not vectorized.

## Test images

`astronaut.png` and `camera.png` come from the scikit-image sample data. `camera_noisy.png` is `camera.png` with Gaussian noise (standard deviation 10) added.
