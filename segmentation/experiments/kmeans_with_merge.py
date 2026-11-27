import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from skimage import measure
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import input_image, npz_path, save_figure

start = time.perf_counter()

# =========================
# 1. Read image
# =========================
path = input_image()
img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

H, W, _ = img_rgb.shape

# =========================
# 2. RGB -> YCbCr
# =========================
img_rgb_f = img_rgb.astype(np.float64)

R = img_rgb_f[:, :, 0]
G = img_rgb_f[:, :, 1]
B = img_rgb_f[:, :, 2]

Y  = 0.299 * R + 0.587 * G + 0.114 * B
Cb = -0.169 * R - 0.331 * G + 0.5 * B
Cr = 0.5 * R - 0.419 * G - 0.081 * B

# =========================
# gradient (improvement i)
# =========================
gx = cv2.Sobel(Y, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(Y, cv2.CV_64F, 0, 1, ksize=3)
g = np.sqrt(gx**2 + gy**2)

# =========================
# parameters
# =========================
K = 500
lambda1 = 0.6
lambda2 = 0.8
max_iter = 10

np.random.seed(0)

# =========================
# initialize centers
# =========================
random_rows = np.random.randint(0, H, size=K)
random_cols = np.random.randint(0, W, size=K)

centers = np.zeros((K, 5), dtype=np.float64)

L = 5

for k in range(K):
    m, n = random_rows[k], random_cols[k]

    best_m, best_n = m, n
    best_grad = float("inf")

    for a in range(-L, L+1):
        for b in range(-L, L+1):
            mm, nn = m + a, n + b
            if 0 <= mm < H and 0 <= nn < W:
                if g[mm, nn] < best_grad:
                    best_grad = g[mm, nn]
                    best_m, best_n = mm, nn

    centers[k] = [best_m, best_n, Y[best_m, best_n], Cb[best_m, best_n], Cr[best_m, best_n]]

labels = np.zeros((H, W), dtype=np.int32)

Sx = int(H / (K**0.25))
Sy = int(W / (K**0.25))

# =========================
# K-means
# =========================
for it in range(max_iter):
    print(f"Iteration {it+1}")

    for i in range(H):
        for j in range(W):

            best_k = 0
            best_d = float("inf")

            for k in range(K):
                mk, nk, yk, cbk, crk = centers[k]

                if abs(i - mk) > Sx or abs(j - nk) > Sy:
                    continue

                d = lambda1*((i-mk)**2+(j-nk)**2) + \
                    lambda2*(Y[i,j]-yk)**2 + \
                    (Cb[i,j]-cbk)**2 + \
                    (Cr[i,j]-crk)**2

                if d < best_d:
                    best_d = d
                    best_k = k

            labels[i,j] = best_k

    new_centers = np.zeros_like(centers)
    counts = np.zeros(K)

    for i in range(H):
        for j in range(W):
            k = labels[i,j]
            new_centers[k,0] += i
            new_centers[k,1] += j
            new_centers[k,2] += Y[i,j]
            new_centers[k,3] += Cb[i,j]
            new_centers[k,4] += Cr[i,j]
            counts[k] += 1

    for k in range(K):
        if counts[k] > 0:
            new_centers[k] /= counts[k]

    if np.allclose(centers, new_centers, atol=1e-3):
        print("Converged")
        break

    centers = new_centers

# =========================
# connected component refinement
# =========================
new_labels = np.zeros_like(labels)
cur = 0

for k in range(K):
    mask = (labels == k)
    comp = measure.label(mask, connectivity=1)

    for c in range(1, comp.max()+1):
        new_labels[comp == c] = cur
        cur += 1

labels = new_labels
K = cur

print("After CC, K =", K)

# =========================
# compute superpixel stats
# =========================
sumY = np.zeros(K)
sumCb = np.zeros(K)
sumCr = np.zeros(K)
cnt = np.zeros(K)

for i in range(H):
    for j in range(W):
        r = labels[i,j]
        sumY[r]+=Y[i,j]
        sumCb[r]+=Cb[i,j]
        sumCr[r]+=Cr[i,j]
        cnt[r]+=1

meanY = sumY/np.maximum(cnt,1)
meanCb = sumCb/np.maximum(cnt,1)
meanCr = sumCr/np.maximum(cnt,1)

# =========================
# build adjacency
# =========================
adj = [set() for _ in range(K)]

for i in range(H):
    for j in range(W):
        r = labels[i,j]
        for di,dj in [(1,0),(0,1)]:
            ni,nj = i+di,j+dj
            if ni<H and nj<W:
                nr = labels[ni,nj]
                if nr!=r:
                    adj[r].add(nr)
                    adj[nr].add(r)

# =========================
# Union-Find merge
# =========================
parent = list(range(K))

def find(x):
    if parent[x]!=x:
        parent[x]=find(parent[x])
    return parent[x]

def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb:
        parent[rb]=ra

merge_lambda = 0.8
threshold = 300

for r in range(K):
    for nr in adj[r]:
        ra, rb = find(r), find(nr)
        if ra==rb: continue

        d = merge_lambda*(meanY[ra]-meanY[rb])**2 + \
            (meanCb[ra]-meanCb[rb])**2 + \
            (meanCr[ra]-meanCr[rb])**2

        if d < threshold:
            union(ra,rb)

# =========================
# relabel
# =========================
new_labels = np.zeros_like(labels)
mp = {}
nid = 0

for i in range(H):
    for j in range(W):
        r = find(labels[i,j])
        if r not in mp:
            mp[r]=nid
            nid+=1
        new_labels[i,j]=mp[r]

labels = new_labels
K = nid

print("After merge, K =", K)

# =========================
# recompute mean
# =========================
sumY = np.zeros(K)
sumCb = np.zeros(K)
sumCr = np.zeros(K)
cnt = np.zeros(K)

for i in range(H):
    for j in range(W):
        r = labels[i,j]
        sumY[r]+=Y[i,j]
        sumCb[r]+=Cb[i,j]
        sumCr[r]+=Cr[i,j]
        cnt[r]+=1

meanY = sumY/np.maximum(cnt,1)
meanCb = sumCb/np.maximum(cnt,1)
meanCr = sumCr/np.maximum(cnt,1)

# =========================
# build result image
# =========================
seg = np.zeros((H,W,3),dtype=np.uint8)

for i in range(H):
    for j in range(W):
        r = labels[i,j]
        y,cb,cr = meanY[r],meanCb[r],meanCr[r]

        Rr = y + 1.402*cr
        Gg = y - 0.344136*cb - 0.714136*cr
        Bb = y + 1.772*cb

        seg[i,j]=np.clip([Rr,Gg,Bb],0,255)

# =========================
# visualization
# =========================
rand_colors = np.random.randint(0,256,(K,3),dtype=np.uint8)
label_img = rand_colors[labels]

end = time.perf_counter()
print("Time:", end-start)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(img_rgb); plt.title("Original"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(seg); plt.title("Merged Result"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(label_img); plt.title("Labels"); plt.axis("off")
save_figure("experiment_kmeans_with_merge.png")
