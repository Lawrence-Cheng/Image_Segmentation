import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
import time
from common import input_image, npz_path, save_figure

start = time.perf_counter()

# =========================
# 1. Load first-stage merged result
# =========================
data = np.load(npz_path("first_stage_merge_result.npz"))

labels = data["labels"].astype(np.int32)
Y  = data["Y"]
Cb = data["Cb"]
Cr = data["Cr"]

H, W = labels.shape
K = labels.max() + 1

print("Loaded first-stage result")
print("Initial K =", K)


# =========================
# 2. Build h1, h2 filters
#    Second stage uses broader-range features:
#    smaller delta + larger L
# =========================
def build_h1(L=8, delta=0.25):
    """
    h1[n] = C * sgn(n) * exp(-delta * |n|)
    Step-edge filter
    """
    n = np.arange(-L, L + 1)
    h1 = np.sign(n) * np.exp(-delta * np.abs(n))

    # normalization
    h1 = h1 / (np.sum(np.abs(h1)) + 1e-8)
    return h1


def build_h2(L=8, delta=0.25):
    """
    h2[n] = (2π - 4π²δ²n²) exp(-πδ²n²)
    Ridge / LoG-like filter
    """
    n = np.arange(-L, L + 1)

    h2 = (
        2 * np.pi
        - 4 * (np.pi ** 2) * (delta ** 2) * (n ** 2)
    ) * np.exp(-np.pi * (delta ** 2) * (n ** 2))

    # zero-mean
    h2 = h2 - np.mean(h2)

    # energy normalization
    h2 = h2 / (np.sqrt(np.sum(h2 ** 2)) + 1e-8)
    return h2


def apply_filter(img, h):
    """
    Apply 1D filter along horizontal and vertical directions.
    """
    gx = cv2.filter2D(img, -1, h.reshape(1, -1))
    gy = cv2.filter2D(img, -1, h.reshape(-1, 1))
    return gx, gy


# =========================
# 3. Compute second-stage edge / ridge responses
# =========================
h1 = build_h1(L=8, delta=0.25)
h2 = build_h2(L=8, delta=0.25)

gx1, gy1 = apply_filter(Y, h1)
G = np.sqrt(gx1 ** 2 + gy1 ** 2)

gx2, gy2 = apply_filter(Y, h2)
Laplacian_like = np.sqrt(gx2 ** 2 + gy2 ** 2)

# Normalize edge responses.
# This makes w2, w3 easier to tune.
G = G / (np.max(G) + 1e-8)
Laplacian_like = Laplacian_like / (np.max(Laplacian_like) + 1e-8)


# =========================
# 4. Relabel labels to be continuous
# =========================
def relabel_continuous(labels):
    unique_labels = np.unique(labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}

    new_labels = np.zeros_like(labels)
    for i in range(labels.shape[0]):
        for j in range(labels.shape[1]):
            new_labels[i, j] = label_map[labels[i, j]]

    return new_labels, len(unique_labels)


labels, K = relabel_continuous(labels)
print("After relabel, K =", K)


# =========================
# 5. Compute region statistics
# =========================
def compute_region_stats(labels, Y, Cb, Cr, gx, gy, G):
    """
    For every region:
    - average Y, Cb, Cr
    - area
    - average gx, gy
    - average gradient magnitude
    - boundary length
    """
    K = labels.max() + 1

    sumY = np.zeros(K)
    sumCb = np.zeros(K)
    sumCr = np.zeros(K)

    sum_gx = np.zeros(K)
    sum_gy = np.zeros(K)
    sum_G  = np.zeros(K)

    area = np.zeros(K)
    boundary_len = np.zeros(K)

    for i in range(H):
        for j in range(W):
            r = labels[i, j]

            sumY[r] += Y[i, j]
            sumCb[r] += Cb[i, j]
            sumCr[r] += Cr[i, j]

            sum_gx[r] += gx[i, j]
            sum_gy[r] += gy[i, j]
            sum_G[r]  += abs(G[i, j])

            area[r] += 1

            # Check whether this pixel is on region boundary.
            for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    if labels[ni, nj] != r:
                        boundary_len[r] += 1
                        break

    meanY = sumY / np.maximum(area, 1)
    meanCb = sumCb / np.maximum(area, 1)
    meanCr = sumCr / np.maximum(area, 1)

    mean_gx = sum_gx / np.maximum(area, 1)
    mean_gy = sum_gy / np.maximum(area, 1)
    mean_G  = sum_G  / np.maximum(area, 1)

    return meanY, meanCb, meanCr, mean_gx, mean_gy, mean_G, area, boundary_len


# =========================
# 6. Build adjacency and boundary information
# =========================
def build_adjacency_and_boundary(labels, G, Laplacian_like):
    """
    adj:
        set of adjacent region pairs

    boundary_G[(a,b)]:
        gradient values on boundary between a and b

    boundary_L[(a,b)]:
        ridge / Laplacian-like values on boundary between a and b

    contact_len[(a,b)]:
        length of shared boundary between a and b
    """
    adj = set()
    boundary_G = defaultdict(list)
    boundary_L = defaultdict(list)
    contact_len = defaultdict(int)

    for i in range(H):
        for j in range(W):
            a = labels[i, j]

            # compare with lower neighbor
            if i + 1 < H:
                b = labels[i + 1, j]
                if a != b:
                    key = (min(a, b), max(a, b))
                    adj.add(key)
                    boundary_G[key].append(abs(G[i, j]))
                    boundary_L[key].append(abs(Laplacian_like[i, j]))
                    contact_len[key] += 1

            # compare with right neighbor
            if j + 1 < W:
                b = labels[i, j + 1]
                if a != b:
                    key = (min(a, b), max(a, b))
                    adj.add(key)
                    boundary_G[key].append(abs(G[i, j]))
                    boundary_L[key].append(abs(Laplacian_like[i, j]))
                    contact_len[key] += 1

    return adj, boundary_G, boundary_L, contact_len


# =========================
# 7. Union-Find
# =========================
def make_union_find(K):
    parent = list(range(K))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    return parent, find, union


# =========================
# 8. One adaptive merge stage
# =========================
def adaptive_merge_stage(
    labels,
    base_threshold=6.0,
    w1=0.8,
    w2=0.3,
    w3=0.3,
    w4=0.2,
    alpha=0.5,
    beta=0.5,
    p=0.4,
    small_area_factor=2.0,
    small_area_boost=1.35,
    short_contact_ratio=0.15,
    short_contact_penalty=0.70,
    large_gradient_percentile=70,
    large_gradient_boost=1.25,
    max_rounds=2
):
    """
    Perform adaptive threshold merging.

    Important:
    The merge rule in code is:
        if dist < threshold: merge

    Therefore:
        larger threshold  -> easier to merge
        smaller threshold -> harder to merge
    """

    for round_id in range(max_rounds):
        print(f"\nAdaptive merge round {round_id + 1}/{max_rounds}")

        labels, K = relabel_continuous(labels)

        meanY, meanCb, meanCr, mean_gx, mean_gy, mean_G, area, boundary_len = compute_region_stats(
            labels, Y, Cb, Cr, gx1, gy1, G
        )

        adj, boundary_G, boundary_L, contact_len = build_adjacency_and_boundary(
            labels, G, Laplacian_like
        )

        print("Current K =", K)
        print("Adjacent pairs =", len(adj))

        parent, find, union = make_union_find(K)

        # Small-area standard.
        # Original document suggests M*N/5000.
        # In second stage, we increase this criterion.
        base_small_area = (H * W) / 5000
        small_area_threshold = small_area_factor * base_small_area

        # Large-gradient criterion.
        region_grad_strength = mean_gx ** 2 + mean_gy ** 2
        grad_cutoff = np.percentile(region_grad_strength, large_gradient_percentile)

        merge_count = 0

        for a, b in adj:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue

            key = (min(a, b), max(a, b))

            # -------------------------
            # Dissimilarity calculation
            # -------------------------

            # Color difference
            color_term = (
                w1 * (meanY[a] - meanY[b]) ** 2
                + (meanCb[a] - meanCb[b]) ** 2
                + (meanCr[a] - meanCr[b]) ** 2
            )

            # Boundary average gradient and Laplacian-like response
            G_ab = np.mean(boundary_G[key]) if len(boundary_G[key]) > 0 else 0.0
            L_ab = np.mean(boundary_L[key]) if len(boundary_L[key]) > 0 else 0.0

            # Texture / material difference
            dg = abs(mean_G[a] ** p - mean_G[b] ** p)

            dist = np.sqrt(
                color_term
                + w2 * (G_ab ** alpha)
                + w3 * (L_ab ** beta)
                + w4 * dg
            )

            # -------------------------
            # Adaptive threshold
            # -------------------------
            adaptive_th = base_threshold

            # (i) Small region: easier to merge.
            # Since dist < threshold means merge,
            # easier merge means threshold should be larger.
            t1 = min(area[a], area[b])
            if t1 < small_area_threshold:
                adaptive_th *= small_area_boost

            # (ii) Short shared boundary: harder to merge.
            # t2 = len(AB) / min(len(A), len(B))
            lenA = max(boundary_len[a], 1)
            lenB = max(boundary_len[b], 1)
            lenAB = contact_len[key]
            t2 = lenAB / min(lenA, lenB)

            if t2 < short_contact_ratio:
                adaptive_th *= short_contact_penalty

            # (iii) Both regions are large-gradient regions:
            # easier to merge because they may belong to same texture.
            gA = region_grad_strength[a]
            gB = region_grad_strength[b]

            if min(gA, gB) > grad_cutoff:
                adaptive_th *= large_gradient_boost

            # -------------------------
            # Merge decision
            # -------------------------
            if dist < adaptive_th:
                union(a, b)
                merge_count += 1

        # Apply union-find result
        new_labels = np.zeros_like(labels)
        label_map = {}
        current = 0

        for i in range(H):
            for j in range(W):
                r = find(labels[i, j])
                if r not in label_map:
                    label_map[r] = current
                    current += 1
                new_labels[i, j] = label_map[r]

        labels = new_labels

        print("Merged pairs =", merge_count)
        print("After K =", current)

        # If no merge happens, stop early.
        if merge_count == 0:
            break

    labels, K = relabel_continuous(labels)
    return labels, K


# =========================
# 9. Second-stage merge parameters
# =========================
labels, K = adaptive_merge_stage(
    labels,

    # Second stage should be easier to merge than first stage.
    base_threshold=6.0,

    # Feature weights.
    # w2/w3 are not too large because second stage focuses on large-scale regions.
    w1=0.85,
    w2=0.25,
    w3=0.25,
    w4=0.15,

    alpha=0.5,
    beta=0.5,
    p=0.4,

    # Adaptive threshold parameters.
    small_area_factor=2.5,
    small_area_boost=1.40,

    short_contact_ratio=0.12,
    short_contact_penalty=0.65,

    large_gradient_percentile=70,
    large_gradient_boost=1.25,

    max_rounds=2
)

print("\nFinal K after second stage =", K)


# =========================
# 10. Save second-stage result
# =========================
np.savez(
    npz_path("second_stage_adaptive_merge_result.npz"),
    labels=labels,
    Y=Y,
    Cb=Cb,
    Cr=Cr,
    G=G,
    Laplacian_like=Laplacian_like,
    gx1=gx1,
    gy1=gy1,
    gx2=gx2,
    gy2=gy2,
    K=K
)

print("Saved to second_stage_adaptive_merge_result.npz")


# =========================
# 11. Build mean-color segmentation result
# =========================
meanY, meanCb, meanCr, _, _, _, area, _ = compute_region_stats(
    labels, Y, Cb, Cr, gx1, gy1, G
)

seg_Y = np.zeros((H, W))
seg_Cb = np.zeros((H, W))
seg_Cr = np.zeros((H, W))

for i in range(H):
    for j in range(W):
        r = labels[i, j]
        seg_Y[i, j] = meanY[r]
        seg_Cb[i, j] = meanCb[r]
        seg_Cr[i, j] = meanCr[r]

# YCbCr -> RGB
seg_R = seg_Y + 1.402 * seg_Cr
seg_G = seg_Y - 0.344136 * seg_Cb - 0.714136 * seg_Cr
seg_B = seg_Y + 1.772 * seg_Cb

seg_rgb = np.stack([seg_R, seg_G, seg_B], axis=2)
seg_rgb = np.clip(seg_rgb, 0, 255).astype(np.uint8)


# =========================
# 12. Visualization
# =========================
rand_colors = np.random.randint(0, 256, size=(K, 3), dtype=np.uint8)
label_img = rand_colors[labels]

end = time.perf_counter()
print("Execution time:", end - start, "seconds")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.title(f"Second Stage Mean RGB\nK={K}")
plt.imshow(seg_rgb)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Second Stage Label Map\nK={K}")
plt.imshow(label_img)
plt.axis("off")

plt.tight_layout()
save_figure("stage3_adaptive_merge.png")
