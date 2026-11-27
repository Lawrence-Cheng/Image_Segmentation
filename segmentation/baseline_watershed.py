import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import input_image, npz_path, save_figure

# =========================
# 1. Read image (grayscale)
# =========================
path = input_image()
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
H, W = img.shape

# =========================
# Step 1: Gradient
# g = sqrt(gx^2 + gy^2)
# =========================
gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

g = np.sqrt(gx**2 + gy**2)

# =========================
# Step 2: Quantization
# L = round(g / Q)
# =========================
Q = 100
L = np.round(g / Q).astype(np.int32)

max_level = L.max()

# =========================
# Step 3: initial regions (L == 0)
# =========================
from skimage import measure

labels = measure.label(L == 0, connectivity=1)
current_label = labels.max()

# =========================
# Neighbor definition
# =========================
neighbors = [(-1,0),(1,0),(0,-1),(0,1)]

# =========================
# Step 4~7: flooding process
# =========================
for level in range(1, max_level + 1):
    print(f"Processing level {level}")

    changed = True

    while changed:
        changed = False

        for i in range(H):
            for j in range(W):

                if L[i, j] != level or labels[i, j] != 0:
                    continue

                neighbor_labels = []

                # check neighbors
                for di, dj in neighbors:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < H and 0 <= nj < W:
                        if labels[ni, nj] != 0:
                            neighbor_labels.append(labels[ni, nj])

                if len(neighbor_labels) == 1:
                    # Step 5-1: only one region
                    labels[i, j] = neighbor_labels[0]
                    changed = True

                elif len(neighbor_labels) >= 2:
                    # Step 5-2: multiple regions → pick one (simple priority)
                    labels[i, j] = neighbor_labels[0]
                    changed = True

    # =========================
    # Step 6: new regions
    # =========================
    for i in range(H):
        for j in range(W):
            if L[i, j] == level and labels[i, j] == 0:
                current_label += 1
                labels[i, j] = current_label

# =========================
# Visualization
# =========================
seg_color = np.zeros((H, W, 3), dtype=np.uint8)

# random color per region
np.random.seed(0)
colors = np.random.randint(0, 255, size=(current_label + 1, 3))

for i in range(H):
    for j in range(W):
        seg_color[i, j] = colors[labels[i, j]]

plt.figure(figsize=(12,5))

plt.subplot(1,3,1)
plt.title("Original")
plt.imshow(img, cmap="gray")
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Gradient")
plt.imshow(g, cmap="gray")
plt.axis("off")

plt.subplot(1,3,3)
plt.title(f"Watershed Segmentation(Q = {Q})")
plt.imshow(seg_color)
plt.axis("off")

plt.tight_layout()
save_figure("baseline_watershed.png")
