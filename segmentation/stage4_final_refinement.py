import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time
from common import input_image, npz_path, save_figure

start = time.perf_counter()

# =========================
# 1. Load second-stage result
# =========================
data = np.load(npz_path("second_stage_adaptive_merge_result.npz"))

labels = data["labels"].astype(np.int32)
Y  = data["Y"]
Cb = data["Cb"]
Cr = data["Cr"]

G  = data["G"]                         # normalized gradient magnitude
Laplacian_like = data["Laplacian_like"] # normalized ridge / LoG-like response

H, W = labels.shape
K = labels.max() + 1

print("Loaded second-stage result")
print("Initial K =", K)


# =========================
# 2. Relabel labels to be continuous
# =========================
def relabel_continuous(labels):
    unique_labels = np.unique(labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}

    new_labels = np.zeros_like(labels)

    for i in range(labels.shape[0]):
        for j in range(labels.shape[1]):
            new_labels[i, j] = label_map[labels[i, j]]

    return new_labels, len(unique_labels)


# =========================
# 3. Compute region statistics
# =========================
def compute_region_stats(labels):
    """
    For each region, compute:
    - mean Y, Cb, Cr
    - mean gradient magnitude
    - area
    - boundary length
    """
    K = labels.max() + 1

    sumY = np.zeros(K)
    sumCb = np.zeros(K)
    sumCr = np.zeros(K)
    sumG = np.zeros(K)

    area = np.zeros(K)
    boundary_len = np.zeros(K)

    for i in range(H):
        for j in range(W):
            r = labels[i, j]

            sumY[r]  += Y[i, j]
            sumCb[r] += Cb[i, j]
            sumCr[r] += Cr[i, j]
            sumG[r]  += abs(G[i, j])

            area[r] += 1

            # If this pixel touches another region, count it as boundary pixel
            for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                ni, nj = i + di, j + dj

                if 0 <= ni < H and 0 <= nj < W:
                    if labels[ni, nj] != r:
                        boundary_len[r] += 1
                        break

    meanY  = sumY  / np.maximum(area, 1)
    meanCb = sumCb / np.maximum(area, 1)
    meanCr = sumCr / np.maximum(area, 1)
    meanG  = sumG  / np.maximum(area, 1)

    return meanY, meanCb, meanCr, meanG, area, boundary_len


# =========================
# 4. Build adjacency and boundary information
# =========================
def build_adjacency_and_boundary(labels):
    """
    Build:
    - adj: set of adjacent region pairs
    - boundary_G[(a,b)]: gradient values on A-B boundary
    - boundary_L[(a,b)]: Laplacian-like values on A-B boundary
    - contact_len[(a,b)]: shared boundary length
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
# 5. Union-Find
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
# 6. Conservative small-region cleanup
# =========================
def small_region_cleanup(
    labels,
    min_area,
    cleanup_threshold=4.0,
    boundary_edge_threshold=0.20,
    max_rounds=1,
    w1=0.85,
    w2=0.25,
    w3=0.25,
    w4=0.10,
    alpha=0.5,
    beta=0.5,
    p=0.4
):
    """
    Conservative small-region cleanup.

    This is optional and intentionally conservative:
    - only small regions are considered
    - not every small region is forced to merge
    - strong boundary prevents merging
    """

    def compute_general_dist(a, b, meanY, meanCb, meanCr, meanG, boundary_G, boundary_L):
        key = (min(a, b), max(a, b))

        color_term = (
            w1 * (meanY[a] - meanY[b]) ** 2
            + (meanCb[a] - meanCb[b]) ** 2
            + (meanCr[a] - meanCr[b]) ** 2
        )

        G_ab = np.mean(boundary_G[key]) if len(boundary_G[key]) > 0 else 0.0
        L_ab = np.mean(boundary_L[key]) if len(boundary_L[key]) > 0 else 0.0

        dg = abs(meanG[a] ** p - meanG[b] ** p)

        dist = np.sqrt(
            color_term
            + w2 * (G_ab ** alpha)
            + w3 * (L_ab ** beta)
            + w4 * dg
        )

        return dist

    for round_id in range(max_rounds):
        print(f"\nSmall-region cleanup round {round_id + 1}/{max_rounds}")

        labels, K = relabel_continuous(labels)

        meanY, meanCb, meanCr, meanG, area, boundary_len = compute_region_stats(labels)
        adj, boundary_G, boundary_L, contact_len = build_adjacency_and_boundary(labels)

        neighbors = [[] for _ in range(K)]

        for a, b in adj:
            neighbors[a].append(b)
            neighbors[b].append(a)

        parent, find, union = make_union_find(K)

        merge_count = 0

        for r in range(K):
            if area[r] >= min_area:
                continue

            if len(neighbors[r]) == 0:
                continue

            best_neighbor = None
            best_dist = float("inf")

            for nb in neighbors[r]:
                d = compute_general_dist(
                    r, nb,
                    meanY, meanCb, meanCr, meanG,
                    boundary_G, boundary_L
                )

                if d < best_dist:
                    best_dist = d
                    best_neighbor = nb

            if best_neighbor is not None:
                key = (min(r, best_neighbor), max(r, best_neighbor))

                mean_boundary_G = np.mean(boundary_G[key]) if len(boundary_G[key]) > 0 else 0.0
                mean_boundary_L = np.mean(boundary_L[key]) if len(boundary_L[key]) > 0 else 0.0

                if (
                    best_dist < cleanup_threshold
                    and mean_boundary_G < boundary_edge_threshold
                    and mean_boundary_L < boundary_edge_threshold
                ):
                    union(r, best_neighbor)
                    merge_count += 1

        new_labels = np.zeros_like(labels)
        label_map = {}
        current = 0

        for i in range(H):
            for j in range(W):
                root = find(labels[i, j])

                if root not in label_map:
                    label_map[root] = current
                    current += 1

                new_labels[i, j] = label_map[root]

        labels = new_labels

        print("Before K =", K)
        print("After  K =", current)
        print("Small regions merged =", merge_count)

        if merge_count == 0:
            break

    labels, K = relabel_continuous(labels)
    return labels, K


# =========================
# 7. Shading-aware Mutual Best Neighbor Merge
# =========================
def shading_mutual_best_neighbor_merge(
    labels,
    texture_grad_threshold=0.15,
    chroma_threshold=12.0,
    y_threshold=55.0,
    boundary_g_threshold=0.22,
    boundary_l_threshold=0.22,
    contact_ratio_threshold=0.03,
    y_weight=0.12,
    boundary_weight=3.0,
    max_rounds=4
):
    """
    Shading-aware mutual best neighbor merge.

    Idea:
    - A chooses its most similar adjacent region B
    - B must also choose A
    - only mutual best pairs are merged

    This is more selective than ordinary threshold merging.
    It is useful for smooth shading areas such as face / shoulder.
    """

    for round_id in range(max_rounds):
        print(f"\nMutual-best shading merge round {round_id + 1}/{max_rounds}")

        labels, K = relabel_continuous(labels)

        meanY, meanCb, meanCr, meanG, area, boundary_len = compute_region_stats(labels)
        adj, boundary_G, boundary_L, contact_len = build_adjacency_and_boundary(labels)

        # For each region, record its best neighbor
        best_neighbor = np.full(K, -1, dtype=np.int32)
        best_score = np.full(K, np.inf, dtype=np.float64)

        # Store candidate pairs to avoid recomputing too much
        valid_pair_score = {}

        for a, b in adj:
            key = (min(a, b), max(a, b))

            # Avoid texture-heavy regions such as hat / hair / feather
            if meanG[a] > texture_grad_threshold or meanG[b] > texture_grad_threshold:
                continue

            G_ab = np.mean(boundary_G[key]) if len(boundary_G[key]) > 0 else 0.0
            L_ab = np.mean(boundary_L[key]) if len(boundary_L[key]) > 0 else 0.0

            # If boundary is too strong, do not merge
            if G_ab > boundary_g_threshold or L_ab > boundary_l_threshold:
                continue

            # Avoid merging regions that only touch at a tiny boundary
            lenA = max(boundary_len[a], 1)
            lenB = max(boundary_len[b], 1)
            lenAB = contact_len[key]
            contact_ratio = lenAB / min(lenA, lenB)

            if contact_ratio < contact_ratio_threshold:
                continue

            # Chroma similarity: same material / same color family
            chroma_dist = np.sqrt(
                (meanCb[a] - meanCb[b]) ** 2
                + (meanCr[a] - meanCr[b]) ** 2
            )

            # Luminance distance: allow larger variation for shading
            y_dist = abs(meanY[a] - meanY[b])

            if chroma_dist > chroma_threshold:
                continue

            if y_dist > y_threshold:
                continue

            # Score: lower = more similar
            # Y is weighted weakly to allow smooth shading.
            # Boundary still matters.
            score = (
                chroma_dist
                + y_weight * y_dist
                + boundary_weight * (G_ab + L_ab)
            )

            valid_pair_score[key] = score

            if score < best_score[a]:
                best_score[a] = score
                best_neighbor[a] = b

            if score < best_score[b]:
                best_score[b] = score
                best_neighbor[b] = a

        parent, find, union = make_union_find(K)

        merge_count = 0

        # Merge only mutual best neighbors
        for a in range(K):
            b = best_neighbor[a]

            if b == -1:
                continue

            # mutual best condition
            if best_neighbor[b] != a:
                continue

            if a > b:
                continue

            union(a, b)
            merge_count += 1

        new_labels = np.zeros_like(labels)
        label_map = {}
        current = 0

        for i in range(H):
            for j in range(W):
                root = find(labels[i, j])

                if root not in label_map:
                    label_map[root] = current
                    current += 1

                new_labels[i, j] = label_map[root]

        labels = new_labels

        print("Before K =", K)
        print("After  K =", current)
        print("Mutual-best merged =", merge_count)

        if merge_count == 0:
            break

    labels, K = relabel_continuous(labels)
    return labels, K


# =========================
# 8. Run final refinement
# =========================

# Optional: conservative cleanup.
# Since your current main issue is shading, we keep this very conservative.
enable_small_cleanup = True

if enable_small_cleanup:
    min_area = H * W / 12000   # about 21.8 for 512x512, very conservative

    labels, K = small_region_cleanup(
        labels,
        min_area=min_area,
        cleanup_threshold=3.5,
        boundary_edge_threshold=0.15,
        max_rounds=1,
        w1=0.85,
        w2=0.25,
        w3=0.25,
        w4=0.10,
        alpha=0.5,
        beta=0.5,
        p=0.4
    )
else:
    min_area = 0


# Main improvement: shading-aware mutual best neighbor merge
labels, K = shading_mutual_best_neighbor_merge(
    labels,
    texture_grad_threshold=0.15,
    chroma_threshold=12.0,
    y_threshold=55.0,
    boundary_g_threshold=0.22,
    boundary_l_threshold=0.22,
    contact_ratio_threshold=0.03,
    y_weight=0.12,
    boundary_weight=3.0,
    max_rounds=5
)

print("\nFinal K after v4 refinement =", K)


# =========================
# 9. Save refined result
# =========================
np.savez(
    npz_path("final_refined_merge_result_v4.npz"),
    labels=labels,
    Y=Y,
    Cb=Cb,
    Cr=Cr,
    G=G,
    Laplacian_like=Laplacian_like,
    K=K
)

print("Saved to final_refined_merge_result_v4.npz")


# =========================
# 10. Build mean-color segmentation result
# =========================
meanY, meanCb, meanCr, meanG, area, boundary_len = compute_region_stats(labels)

seg_Y = np.zeros((H, W))
seg_Cb = np.zeros((H, W))
seg_Cr = np.zeros((H, W))

for i in range(H):
    for j in range(W):
        r = labels[i, j]
        seg_Y[i, j]  = meanY[r]
        seg_Cb[i, j] = meanCb[r]
        seg_Cr[i, j] = meanCr[r]

# YCbCr -> RGB
seg_R = seg_Y + 1.402 * seg_Cr
seg_G = seg_Y - 0.344136 * seg_Cb - 0.714136 * seg_Cr
seg_B = seg_Y + 1.772 * seg_Cb

seg_rgb = np.stack([seg_R, seg_G, seg_B], axis=2)
seg_rgb = np.clip(seg_rgb, 0, 255).astype(np.uint8)


# =========================
# 11. Visualization
# =========================
rand_colors = np.random.randint(0, 256, size=(K, 3), dtype=np.uint8)
label_img = rand_colors[labels]

end = time.perf_counter()
print("Execution time:", end - start, "seconds")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.title(f"Final v4 Mean RGB\nK={K}")
plt.imshow(seg_rgb)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(
    f"Final v4 Label Map\n"
    f"K={K}, MBN, min_area={min_area:.1f}"
)
plt.imshow(label_img)
plt.axis("off")

plt.tight_layout()
save_figure("stage4_final_refinement.png")
