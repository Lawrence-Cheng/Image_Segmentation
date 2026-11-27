import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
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
# 3. Parameters
# =========================
K = 20
lambda1 = 0.6  
lambda2 = 0.9   
max_iter = 15

np.random.seed(0)

# =========================
# 4. Initialize K centers randomly
#    center = (mk, nk, yk, cbk, crk)
# =========================
random_rows = np.random.randint(0, H, size=K)
random_cols = np.random.randint(0, W, size=K)

centers = np.zeros((K, 5), dtype=np.float64)

for k in range(K):
    m = random_rows[k]
    n = random_cols[k]
    centers[k] = [m, n, Y[m, n], Cb[m, n], Cr[m, n]]

# labels for each pixel
labels = np.zeros((H, W), dtype=np.int32)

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

                spatial_dist = (m - mk) ** 2 + (n - nk) ** 2


                d = np.sqrt(lambda1 * spatial_dist + lambda2 * (y_val - yk) ** 2 + (cb_val - cbk) ** 2 + (cr_val - crk) ** 2)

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
            # if one cluster is empty, reinitialize randomly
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
# 6. Build segmented image
#    use cluster mean color in YCbCr, then convert back to RGB
# =========================
seg_Y  = np.zeros((H, W), dtype=np.float64)
seg_Cb = np.zeros((H, W), dtype=np.float64)
seg_Cr = np.zeros((H, W), dtype=np.float64)

for m in range(H):
    for n in range(W):
        k = labels[m, n]
        seg_Y[m, n]  = centers[k, 2]
        seg_Cb[m, n] = centers[k, 3]
        seg_Cr[m, n] = centers[k, 4]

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
save_figure("baseline_kmeans.png")
