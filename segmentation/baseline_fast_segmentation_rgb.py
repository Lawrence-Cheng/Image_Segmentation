import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import input_image, npz_path, save_figure
path = input_image()
# === Read COLOR image ===
img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)          # OpenCV: BGR
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)        # Convert to RGB for easier reasoning/plotting
H, W, _ = img.shape

# threshold and delta
threshold = 25   # distance threshold in RGB space 
delta = 6

# =========================
# Union-Find (DSU) + region stats (RGB)
# =========================
parent = [0]       # index from 1
sumR   = [0.0]
sumG   = [0.0]
sumB   = [0.0]
cnt    = [0]
colors = [None]    # visualization color per root (randomly color each region)

def find(x: int) -> int:
    x = int(x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def mean_rgb(x: int):
    x = find(x)
    c = max(1, cnt[x])
    return (sumR[x] / c, sumG[x] / c, sumB[x] / c)

def rgb_dist(pix_rgb, mean_rgb_tuple) -> float:
    # average absolute channel difference 
    r, g, b = pix_rgb
    mr, mg, mb = mean_rgb_tuple
    return (abs(r - mr) + abs(g - mg) + abs(b - mb)) / 3.0

def mean_dist(a: int, b: int) -> float:
    # distance between two regions' means
    ma = mean_rgb(a)
    mb = mean_rgb(b)
    return (abs(ma[0] - mb[0]) + abs(ma[1] - mb[1]) + abs(ma[2] - mb[2])) / 3.0

def union(a: int, b: int) -> int:
    a, b = find(a), find(b)
    if a == b:
        return a
    # union by size
    if cnt[a] < cnt[b]:
        a, b = b, a
    parent[b] = a
    sumR[a] += sumR[b]
    sumG[a] += sumG[b]
    sumB[a] += sumB[b]
    cnt[a]  += cnt[b]
    return a

def new_region(pix_rgb) -> int:
    r, g, b = pix_rgb
    rid = len(parent)
    parent.append(rid)
    sumR.append(float(r))
    sumG.append(float(g))
    sumB.append(float(b))
    cnt.append(1)
    colors.append(list(np.random.random(size=3) * 255))
    return rid

def add_pixel(rid: int, pix_rgb):
    rid = find(rid)
    r, g, b = pix_rgb
    sumR[rid] += float(r)
    sumG[rid] += float(g)
    sumB[rid] += float(b)
    cnt[rid]  += 1

# =========================
# label map
# =========================
all_ids_for_each_pixel = np.zeros((H, W), dtype=np.int32)

# =========================
# Main scan (fast segmentation) - COLOR
# =========================
for i in range(H):
    for j in range(W):
        pix = img[i, j].astype(np.float64)  # (R,G,B)

        if i == 0 and j == 0:
            rid = new_region(pix)
            all_ids_for_each_pixel[i, j] = rid
            continue

        # first row: compare only with left
        if i == 0:
            left_id = find(all_ids_for_each_pixel[i, j-1])
            d_left = rgb_dist(pix, mean_rgb(left_id))
            if d_left <= threshold:
                all_ids_for_each_pixel[i, j] = left_id
                add_pixel(left_id, pix)
            else:
                rid = new_region(pix)
                all_ids_for_each_pixel[i, j] = rid
            continue

        # first col: compare only with top
        if j == 0:
            top_id = find(all_ids_for_each_pixel[i-1, j])
            d_top = rgb_dist(pix, mean_rgb(top_id))
            if d_top <= threshold:
                all_ids_for_each_pixel[i, j] = top_id
                add_pixel(top_id, pix)
            else:
                rid = new_region(pix)
                all_ids_for_each_pixel[i, j] = rid
            continue

        # general: compare top and left
        top_id  = find(all_ids_for_each_pixel[i-1, j])
        left_id = find(all_ids_for_each_pixel[i, j-1])

        d_top  = rgb_dist(pix, mean_rgb(top_id))
        d_left = rgb_dist(pix, mean_rgb(left_id))
        d_top_left = mean_dist(top_id, left_id)

        close_top  = (d_top  <= threshold)
        close_left = (d_left <= threshold)

        if close_left and close_top:
            # Case 4: close to both
            chosen = left_id if d_left <= d_top else top_id
            all_ids_for_each_pixel[i, j] = chosen
            add_pixel(chosen, pix)

            # determine if top and left should be merged (your conservative merge rule)
            top_and_left_are_the_same = (d_top_left <= threshold)

            if top_id != left_id and top_and_left_are_the_same:
                new_root = union(top_id, left_id)
                all_ids_for_each_pixel[i, j] = new_root

        elif close_left and (not close_top):
            all_ids_for_each_pixel[i, j] = left_id
            add_pixel(left_id, pix)

        elif close_top and (not close_left):
            all_ids_for_each_pixel[i, j] = top_id
            add_pixel(top_id, pix)

        else:
            rid = new_region(pix)
            all_ids_for_each_pixel[i, j] = rid

# =========================
# Compress labels to final roots
# =========================
for i in range(H):
    for j in range(W):
        all_ids_for_each_pixel[i, j] = find(all_ids_for_each_pixel[i, j])

# =========================
# Small region removal (area < delta) - COLOR
# =========================
neighbors = [(-1,0),(1,0),(0,-1),(0,1)]

def recompute_region_stats():
    # reset sums/counts (keep DSU parent as-is)
    for k in range(1, len(cnt)):
        sumR[k] = sumG[k] = sumB[k] = 0.0
        cnt[k] = 0

    for i in range(H):
        for j in range(W):
            r = find(all_ids_for_each_pixel[i, j])
            all_ids_for_each_pixel[i, j] = r
            rr, gg, bb = img[i, j]
            sumR[r] += float(rr)
            sumG[r] += float(gg)
            sumB[r] += float(bb)
            cnt[r]  += 1

# ensure stats are correct
recompute_region_stats()

havent_finished = True
prev_changed = None
while havent_finished:
    changed = 0

    for i in range(H):
        for j in range(W):
            rid = find(all_ids_for_each_pixel[i, j])
            if cnt[rid] >= delta:
                continue

            pix = img[i, j].astype(np.float64)
            best_mer = None
            smallest = 1e18

            for di, dj in neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    nr = find(all_ids_for_each_pixel[ni, nj])
                    if nr == rid:
                        continue
                    d = rgb_dist(pix, mean_rgb(nr))
                    if d < smallest:
                        smallest = d
                        best_mer = nr

            if best_mer is not None and best_mer != rid:
                all_ids_for_each_pixel[i, j] = best_mer
                changed += 1

    recompute_region_stats()
    # Stop when nothing moved, or when a sweep makes no progress
    # (pixels of adjacent small regions can keep swapping labels).
    if changed == 0 or changed == prev_changed:
        havent_finished = False
    prev_changed = changed

# final compress
for i in range(H):
    for j in range(W):
        all_ids_for_each_pixel[i, j] = find(all_ids_for_each_pixel[i, j])

# =========================
# Output visualization
# 1) 用 region mean 生成「彩色」分割結果（每區塊用其平均 RGB）
# 2) 用 random color 生成彩色 label 圖
# =========================
seg_mean_rgb = np.zeros((H, W, 3), dtype=np.uint8)
seg_color = np.zeros((H, W, 3), dtype=np.uint8)

for i in range(H):
    for j in range(W):
        r = find(all_ids_for_each_pixel[i, j])
        mr, mg, mb = mean_rgb(r)
        seg_mean_rgb[i, j] = np.array([mr, mg, mb], dtype=np.uint8)
        seg_color[i, j] = np.array(colors[r], dtype=np.uint8)

plt.figure(figsize=(12, 4))
plt.subplot(1,3,1); plt.title("Original (RGB)"); plt.imshow(img); plt.axis("off")
plt.subplot(1,3,2); plt.title("Segmented (mean RGB)"); plt.imshow(seg_mean_rgb); plt.axis("off")
plt.subplot(1,3,3); plt.title("Segmented (random colors)"); plt.imshow(seg_color); plt.axis("off")
plt.tight_layout()
save_figure("baseline_fast_segmentation_rgb.png")
