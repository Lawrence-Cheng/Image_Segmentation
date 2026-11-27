"""Build the overview figure and the region-count table from the saved label maps.

Run the four pipeline stages first. This script only reads outputs/*.npz and
draws each stage's region boundaries on the input image.
"""
import os
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import mark_boundaries

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(ROOT, "results")

image_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "astronaut.png")
img = cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

STAGES = [
    ("Stage 1: superpixels", "superpixels_data.npz"),
    ("Stage 2: dissimilarity merge", "first_stage_merge_result.npz"),
    ("Stage 3: adaptive merge", "second_stage_adaptive_merge_result.npz"),
    ("Stage 4a: final refinement", "final_refined_merge_result_v4.npz"),
    ("Stage 4b: RAG boundary merge", "rag_boundary_merge_result.npz"),
]


def region_stats(labels):
    """Return (number of regions, regions of at least 20 pixels, regions under 20 pixels)."""
    _, counts = np.unique(labels, return_counts=True)
    return len(counts), int((counts >= 20).sum()), int((counts < 20).sum())


def mean_color(labels):
    """Paint every region with its mean RGB color."""
    flat = labels.ravel()
    _, inv = np.unique(flat, return_inverse=True)
    out = np.zeros((inv.max() + 1, 3))
    cnt = np.bincount(inv)
    for c in range(3):
        out[:, c] = np.bincount(inv, weights=img[:, :, c].ravel().astype(np.float64)) / cnt
    return out[inv].reshape(img.shape).astype(np.uint8)


rows = []
fig, axes = plt.subplots(2, len(STAGES) + 1, figsize=(4 * (len(STAGES) + 1), 8.4))
axes[0, 0].imshow(img); axes[0, 0].set_title("Input")
axes[1, 0].axis("off")
for col, (title, fname) in enumerate(STAGES, start=1):
    labels = np.load(os.path.join(OUT_DIR, fname))["labels"]
    k, large, small = region_stats(labels)
    rows.append((title, k, large, small))
    axes[0, col].imshow(mark_boundaries(img, labels, color=(1, 1, 0), mode="inner"))
    axes[0, col].set_title(f"{title}\n{k:,} regions")
    axes[1, col].imshow(mean_color(labels))
    axes[1, col].set_title("Region mean color")
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout(h_pad=2.5)
os.makedirs(FIG_DIR, exist_ok=True)
plt.savefig(os.path.join(FIG_DIR, "pipeline_overview.png"), dpi=130, bbox_inches="tight")

print(f"{'Stage':32s} {'Regions':>8s} {'>=20 px':>8s} {'<20 px':>8s}")
for title, k, large, small in rows:
    print(f"{title:32s} {k:8d} {large:8d} {small:8d}")
