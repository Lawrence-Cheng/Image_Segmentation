import numpy as np
import cv2
import matplotlib.pyplot as plt
import time

from skimage import graph, color, segmentation, filters
from common import input_image, npz_path, save_figure

start = time.perf_counter()

# =========================
# 1. Load second-stage result
# =========================
data = np.load(npz_path("second_stage_adaptive_merge_result.npz"))

labels = data["labels"].astype(np.int32)
Y  = data["Y"].astype(np.float64)
Cb = data["Cb"].astype(np.float64)
Cr = data["Cr"].astype(np.float64)

H, W = labels.shape
K = labels.max() + 1

print("Loaded second_stage_adaptive_merge_result.npz")
print("Initial K =", K)


# =========================
# 2. Relabel continuous
# =========================
def relabel_continuous(labels):
    unique = np.unique(labels)
    label_map = {old: new for new, old in enumerate(unique)}

    new_labels = np.zeros_like(labels)

    for i in range(labels.shape[0]):
        for j in range(labels.shape[1]):
            new_labels[i, j] = label_map[labels[i, j]]

    return new_labels, len(unique)


labels, K = relabel_continuous(labels)
print("After relabel K =", K)


# =========================
# 3. Reconstruct RGB from YCbCr
# =========================
R = Y + 1.402 * Cr
G_rgb = Y - 0.344136 * Cb - 0.714136 * Cr
B = Y + 1.772 * Cb

img_rgb = np.stack([R, G_rgb, B], axis=2)
img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)


# =========================
# 4. Build edge map
# =========================
# 用原始 Y 做 Sobel edge
Y_norm = (Y - Y.min()) / (Y.max() - Y.min() + 1e-8)

edge_map = filters.sobel(Y_norm)

# normalize
edge_map = edge_map / (edge_map.max() + 1e-8)

# 可選：稍微強化 edge
edge_map = edge_map ** 0.7


# =========================
# 5. Define RAG merge functions
# =========================
def merge_boundary(graph_obj, src, dst):
    """
    Boundary-based RAG does not store:
    - total color
    - pixel count
    - mean color

    So we do not update color statistics here.
    We only let weight_boundary() update the boundary weights.
    """
    pass


def weight_boundary(graph_obj, src, dst, n):
    """
    After merging src into dst, update the edge weight between dst and neighbor n.

    The boundary weight is updated by weighted average of old boundary weights.
    """
    default = {"weight": 0.0, "count": 0}

    edge_src = graph_obj[src].get(n, default)
    edge_dst = graph_obj[dst].get(n, default)

    w_src = edge_src["weight"]
    c_src = edge_src["count"]

    w_dst = edge_dst["weight"]
    c_dst = edge_dst["count"]

    count = c_src + c_dst

    if count == 0:
        return {"weight": 1.0, "count": 0}

    weight = (w_src * c_src + w_dst * c_dst) / count

    return {"weight": weight, "count": count}


# =========================
# 6. Build boundary RAG
# =========================
rag = graph.rag_boundary(labels, edge_map)

print("RAG nodes =", len(rag.nodes))
print("RAG edges =", len(rag.edges))


# =========================
# 7. Hierarchical merge
# =========================
rag_threshold = 0.12

merged_labels = graph.merge_hierarchical(
    labels,
    rag,
    thresh=rag_threshold,
    rag_copy=False,
    in_place_merge=True,
    merge_func=merge_boundary,
    weight_func=weight_boundary
)

merged_labels, K_new = relabel_continuous(merged_labels)

print("Final K after RAG boundary merge =", K_new)


# =========================
# 8. Build mean-color result
# =========================
def compute_region_mean(labels, Y, Cb, Cr):
    K = labels.max() + 1

    sumY = np.zeros(K)
    sumCb = np.zeros(K)
    sumCr = np.zeros(K)
    count = np.zeros(K)

    for i in range(H):
        for j in range(W):
            r = labels[i, j]
            sumY[r] += Y[i, j]
            sumCb[r] += Cb[i, j]
            sumCr[r] += Cr[i, j]
            count[r] += 1

    meanY = sumY / np.maximum(count, 1)
    meanCb = sumCb / np.maximum(count, 1)
    meanCr = sumCr / np.maximum(count, 1)

    return meanY, meanCb, meanCr


meanY, meanCb, meanCr = compute_region_mean(merged_labels, Y, Cb, Cr)

seg_Y = np.zeros((H, W))
seg_Cb = np.zeros((H, W))
seg_Cr = np.zeros((H, W))

for i in range(H):
    for j in range(W):
        r = merged_labels[i, j]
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
# 9. Save result
# =========================
np.savez(
    npz_path("rag_boundary_merge_result.npz"),
    labels=merged_labels,
    Y=Y,
    Cb=Cb,
    Cr=Cr,
    edge_map=edge_map,
    K=K_new
)

print("Saved to rag_boundary_merge_result.npz")


# =========================
# 10. Visualization
# =========================
rand_colors = np.random.randint(0, 256, size=(K_new, 3), dtype=np.uint8)
label_img = rand_colors[merged_labels]

end = time.perf_counter()
print("Execution time:", end - start, "seconds")

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Sobel Edge Map")
plt.imshow(edge_map, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title(f"RAG Boundary Merge Mean RGB\nK={K_new}, th={rag_threshold}")
plt.imshow(seg_rgb)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"RAG Boundary Label Map\nK={K_new}")
plt.imshow(label_img)
plt.axis("off")

plt.tight_layout()
save_figure("stage4_rag_boundary_merge.png")
