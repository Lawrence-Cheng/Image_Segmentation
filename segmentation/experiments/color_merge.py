import numpy as np
import cv2
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import input_image, npz_path, save_figure

# =========================
# 1. Load saved data
# =========================
data = np.load(npz_path("superpixels_data.npz"))

labels = data["labels"]
Y = data["Y"]
Cb = data["Cb"]
Cr = data["Cr"]

H, W = labels.shape
K = labels.max() + 1

print("Initial superpixels:", K)

# =========================
# 2. Compute mean color for each superpixel
# =========================
sumY = np.zeros(K)
sumCb = np.zeros(K)
sumCr = np.zeros(K)
cnt = np.zeros(K)

for i in range(H):
    for j in range(W):
        k = labels[i, j]
        sumY[k] += Y[i, j]
        sumCb[k] += Cb[i, j]
        sumCr[k] += Cr[i, j]
        cnt[k] += 1

meanY = sumY / (cnt + 1e-8)
meanCb = sumCb / (cnt + 1e-8)
meanCr = sumCr / (cnt + 1e-8)

# =========================
# 3. Union-Find
# =========================
parent = np.arange(K)

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

# =========================
# 4. Find adjacency
# =========================
neighbors = [(-1,0),(1,0),(0,-1),(0,1)]

adj_pairs = set()

for i in range(H):
    for j in range(W):
        k = labels[i, j]

        for di, dj in neighbors:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W:
                nk = labels[ni, nj]
                if k != nk:
                    adj_pairs.add((k, nk))

print("Adjacency pairs:", len(adj_pairs))

# =========================
# 5. Merge condition
# =========================
lambda_merge = 0.6 ########
threshold = 250   ########

for a, b in adj_pairs:

    d = lambda_merge * (meanY[a] - meanY[b])**2 + \
        (meanCb[a] - meanCb[b])**2 + \
        (meanCr[a] - meanCr[b])**2

    if d < threshold:
        union(a, b)

# =========================
# 6. Relabel
# =========================
new_labels = np.zeros_like(labels)

label_map = {}
current_label = 0

for i in range(H):
    for j in range(W):
        root = find(labels[i, j])

        if root not in label_map:
            label_map[root] = current_label
            current_label += 1

        new_labels[i, j] = label_map[root]

print("Final regions:", current_label)

# =========================
# 7. Visualization
# =========================
rand_colors = np.random.randint(0, 256, size=(current_label, 3), dtype=np.uint8)
color_img = rand_colors[new_labels]

plt.figure(figsize=(6,6))
plt.title("Merged Superpixels")
plt.imshow(color_img)
plt.axis("off")
save_figure("experiment_color_merge.png")
