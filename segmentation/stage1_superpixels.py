import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from skimage import measure   # --- improvement (iv)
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
# 2. Convert RGB -> YCbCr
# =========================
img_rgb_f = img_rgb.astype(np.float64)

R = img_rgb_f[:, :, 0]
G = img_rgb_f[:, :, 1]
B = img_rgb_f[:, :, 2]

Y  = 0.299 * R + 0.587 * G + 0.114 * B
Cb = -0.169 * R - 0.331 * G + 0.5 * B
Cr = 0.5 * R - 0.419 * G - 0.081 * B

# =========================
# --- improvement (i)
# Compute gradient using Sobel
# =========================
gx = cv2.Sobel(Y, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(Y, cv2.CV_64F, 0, 1, ksize=3)
g = np.sqrt(gx**2 + gy**2)

# =========================
# 3. Parameters
# =========================
K = 500
lambda1 = 0.6
lambda2 = 0.8
max_iter = 15

np.random.seed(0)

# =========================
# 4. Initialize K centers randomly
# =========================
random_rows = np.random.randint(0, H, size=K)
random_cols = np.random.randint(0, W, size=K)

centers = np.zeros((K, 5), dtype=np.float64)

# --- improvement (i)
L = 5   # search window for gradient minimum

for k in range(K):

    m = random_rows[k]
    n = random_cols[k]

    best_m = m
    best_n = n
    best_grad = float("inf")

    for a in range(-L, L+1):
        for b in range(-L, L+1):

            mm = m + a
            nn = n + b

            if 0 <= mm < H and 0 <= nn < W:

                if g[mm, nn] < best_grad:
                    best_grad = g[mm, nn]
                    best_m = mm
                    best_n = nn

    centers[k] = [best_m, best_n,
                  Y[best_m, best_n],
                  Cb[best_m, best_n],
                  Cr[best_m, best_n]]

# labels for each pixel
labels = np.zeros((H, W), dtype=np.int32)

# --- improvement (ii)
Sx = int(H / (K**0.25))
Sy = int(W / (K**0.25))

# =========================
# 5. K-means iterations
# =========================
for iteration in range(max_iter):
    print(f"Iteration {iteration + 1}/{max_iter}")

    # ---- Assignment step ----
    for m in range(H):
        for n in range(W):

            best_k = 0
            best_dist = float("inf")

            y_val  = Y[m, n]
            cb_val = Cb[m, n]
            cr_val = Cr[m, n]

            for k in range(K):

                mk, nk, yk, cbk, crk = centers[k]

                # --- improvement (ii)
                if abs(mk - m) > Sx or abs(nk - n) > Sy:
                    continue

                spatial_dist = (m - mk) ** 2 + (n - nk) ** 2

                # --- faster distance (no sqrt)
                d = lambda1 * spatial_dist + \
                    lambda2 * (y_val - yk) ** 2 + \
                    (cb_val - cbk) ** 2 + \
                    (cr_val - crk) ** 2

                if d < best_dist:
                    best_dist = d
                    best_k = k

            labels[m, n] = best_k

    # ---- Update step ----
    new_centers = np.zeros((K, 5), dtype=np.float64)
    counts = np.zeros(K, dtype=np.int32)

    for m in range(H):
        for n in range(W):

            k = labels[m, n]

            new_centers[k, 0] += m
            new_centers[k, 1] += n
            new_centers[k, 2] += Y[m, n]
            new_centers[k, 3] += Cb[m, n]
            new_centers[k, 4] += Cr[m, n]

            counts[k] += 1

    for k in range(K):

        if counts[k] > 0:

            new_centers[k] /= counts[k]

        else:

            m = np.random.randint(0, H)
            n = np.random.randint(0, W)

            new_centers[k] = [m, n, Y[m, n], Cb[m, n], Cr[m, n]]

    # convergence check
    if np.allclose(centers, new_centers, atol=1e-3):
        print("Converged.")
        centers = new_centers
        break

    centers = new_centers


# =========================
# --- improvement (iv)
# connected component refinement
# =========================

new_labels = np.zeros_like(labels)
current_label = 0

for k in range(K):

    mask = (labels == k)

    components = measure.label(mask, connectivity=1)

    num_comp = components.max()

    for c in range(1, num_comp + 1):

        new_labels[components == c] = current_label
        current_label += 1

labels = new_labels
K = current_label


# =========================
# 6. Build segmented image
# =========================

# mean color of every region after the connected component refinement
region_count = np.bincount(labels.ravel(), minlength=K)
region_Y  = np.bincount(labels.ravel(), weights=Y.ravel(),  minlength=K) / region_count
region_Cb = np.bincount(labels.ravel(), weights=Cb.ravel(), minlength=K) / region_count
region_Cr = np.bincount(labels.ravel(), weights=Cr.ravel(), minlength=K) / region_count

seg_Y  = np.zeros((H, W), dtype=np.float64)
seg_Cb = np.zeros((H, W), dtype=np.float64)
seg_Cr = np.zeros((H, W), dtype=np.float64)

for m in range(H):
    for n in range(W):

        k = labels[m, n]

        seg_Y[m, n]  = region_Y[k]
        seg_Cb[m, n] = region_Cb[k]
        seg_Cr[m, n] = region_Cr[k]


# YCbCr -> RGB
seg_R = seg_Y + 1.402 * seg_Cr
seg_G = seg_Y - 0.344136 * seg_Cb - 0.714136 * seg_Cr
seg_B = seg_Y + 1.772 * seg_Cb

seg_rgb = np.stack([seg_R, seg_G, seg_B], axis=2)
seg_rgb = np.clip(seg_rgb, 0, 255).astype(np.uint8)

# =========================
# 7. Random-color label image
# =========================

rand_colors = np.random.randint(0, 256, size=(K, 3), dtype=np.uint8)
label_color_img = rand_colors[labels]

end = time.perf_counter()

print("Execution time:", end - start, "seconds")

# =========================
# 8. Show result
# =========================

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_rgb)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title(f"K-means Segmentation (K={K})")
plt.imshow(seg_rgb)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Label Map")
plt.imshow(label_color_img)
plt.axis("off")

plt.tight_layout()
save_figure("stage1_superpixels.png")

# =========================
# 9. Save superpixel result
# =========================

np.savez(
    npz_path("superpixels_data.npz"),
    labels=labels,
    Y=Y,
    Cb=Cb,
    Cr=Cr
)

print("Superpixel data saved to superpixels_data.npz")
