import numpy as np
import cv2
import matplotlib.pyplot as plt
from common import input_image, npz_path, save_figure

# =========================
# 1. Load saved data
# =========================
data = np.load(npz_path("superpixels_data.npz"))

labels = data["labels"]
Y  = data["Y"]
Cb = data["Cb"]
Cr = data["Cr"]

H, W = labels.shape
K = labels.max() + 1

# =========================
# 2. Build h1, h2 filters
# =========================
def build_h1(L=5, delta=0.5):
    n = np.arange(-L, L+1)
    h1 = np.sign(n) * np.exp(-delta * np.abs(n))
    h1 = h1 / np.sum(np.abs(h1))   # normalization
    return h1

def build_h2(L=5, delta=0.5):
    n = np.arange(-L, L+1)
    h2 = (2*np.pi - 4*(np.pi**2)*(delta**2)*(n**2)) * np.exp(-np.pi*(delta**2)*(n**2))
    h2 = h2 - np.mean(h2)          # zero-mean
    h2 = h2 / np.sqrt(np.sum(h2**2))  # normalize energy
    return h2

# =========================
# 3. Apply separable filtering
# =========================
def apply_filter(img, h):
    gx = cv2.filter2D(img, -1, h.reshape(1, -1))   # horizontal
    gy = cv2.filter2D(img, -1, h.reshape(-1, 1))   # vertical
    return gx, gy

h1 = build_h1()
h2 = build_h2()

# gradient (step edge)
gx1, gy1 = apply_filter(Y, h1)
g1 = np.sqrt(gx1**2 + gy1**2)

# ridge / Laplacian-like
gx2, gy2 = apply_filter(Y, h2)
g2 = np.sqrt(gx2**2 + gy2**2)

# =========================
# 4. Region statistics
# =========================
region_Y  = np.zeros(K)
region_Cb = np.zeros(K)
region_Cr = np.zeros(K)
region_g1 = np.zeros(K)
counts = np.zeros(K)

for i in range(H):
    for j in range(W):
        k = labels[i, j]

        region_Y[k]  += Y[i, j]
        region_Cb[k] += Cb[i, j]
        region_Cr[k] += Cr[i, j]
        region_g1[k] += abs(g1[i, j])

        counts[k] += 1

for k in range(K):
    if counts[k] > 0:
        region_Y[k]  /= counts[k]
        region_Cb[k] /= counts[k]
        region_Cr[k] /= counts[k]
        region_g1[k] /= counts[k]

# =========================
# 5. Find adjacency
# =========================
adj = set()

for i in range(H):
    for j in range(W):
        if i+1 < H:
            a, b = labels[i,j], labels[i+1,j]
            if a != b:
                adj.add((min(a,b), max(a,b)))
        if j+1 < W:
            a, b = labels[i,j], labels[i,j+1]
            if a != b:
                adj.add((min(a,b), max(a,b)))

# =========================
# 6. Boundary extraction
# =========================
def get_boundary_pixels(a, b):
    boundary = []
    for i in range(H):
        for j in range(W):
            if labels[i, j] == a:
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < H and 0 <= nj < W:
                        if labels[ni, nj] == b:
                            boundary.append((i, j))
                            break
    return boundary

# =========================
# 7. Union-Find
# =========================
parent = list(range(K))

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

# =========================
# 8. Merge condition (FULL formula)
# =========================
w1, w2, w3, w4 = 1.5, 8.0, 8.0, 0.6
alpha, beta = 0.7, 0.7
p = 0.3
threshold = 6.5

for (a, b) in adj:

    # --- color distance ---
    Ya, Yb = region_Y[a], region_Y[b]
    Cba, Cbb = region_Cb[a], region_Cb[b]
    Cra, Crb = region_Cr[a], region_Cr[b]

    color_dist = (w1 * ((Ya - Yb)**2) + (Cba - Cbb)**2 + (Cra - Crb)**2) ** (1/2)

    # --- dg(A,B) ---
    gA, gB = region_g1[a], region_g1[b]
    dg = abs(gA**p - gB**p)

    # --- boundary gradient ---
    boundary = get_boundary_pixels(a, b)
    if len(boundary) == 0:
        continue

    g1_vals = [g1[i,j] for (i,j) in boundary]
    g2_vals = [g2[i,j] for (i,j) in boundary]

    G_ab = np.mean(g1_vals)
    L_ab = np.mean(g2_vals)

    # --- final dissimilarity ---
    dist = np.sqrt(
        color_dist +
        w2 * (G_ab ** alpha) +
        w3 * (L_ab ** beta) +
        w4 * dg
    )
    print(dist)
    if dist < threshold:
        union(a, b)

# =========================
# 9. Relabel
# =========================
new_labels = np.zeros_like(labels)
label_map = {}
current = 0

for i in range(H):
    for j in range(W):
        r = find(labels[i,j])
        if r not in label_map:
            label_map[r] = current
            current += 1
        new_labels[i,j] = label_map[r]

labels = new_labels
K = current

print("Final K =", K)
# =========================
# 9.5 Save first-stage merged result
# =========================
np.savez(
    npz_path("first_stage_merge_result.npz"),
    labels=labels,      # 初步合併後的 region label map
    Y=Y,
    Cb=Cb,
    Cr=Cr,
    g1=g1,              # step edge response
    g2=g2,              # ridge / Laplacian-like response
    gx1=gx1,
    gy1=gy1,
    gx2=gx2,
    gy2=gy2,
    region_Y=region_Y,
    region_Cb=region_Cb,
    region_Cr=region_Cr,
    region_g1=region_g1,
    counts=counts,
    K=K
)

print("First-stage merged result saved to first_stage_merge_result.npz")

# =========================
# 10. Visualization
# =========================
rand_colors = np.random.randint(0, 256, size=(K, 3), dtype=np.uint8)
vis = rand_colors[labels]

plt.imshow(vis)
plt.title(
    f"Merged Superpixels\n"
    f"Final K = {K}\n"
    f"w1={w1}, w2={w2}, w3={w3}, w4={w4}, alpha={alpha}, beta={beta}, p={p}, th={threshold}"
)
plt.axis("off")
save_figure("stage2_dissimilarity_merge.png")
