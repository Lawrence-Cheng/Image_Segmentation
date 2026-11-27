import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import input_image, npz_path, save_figure

path = input_image()
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
numofRows, numofCols = img.shape

# threshold and delta
threshold = 25
delta = 5

# =========================
# Union-Find (DSU) + region stats
# =========================
parent = [0]        # 讓 index 從 1 開始，parent[0] 不用
sumv   = [0.0]      # sum of grayscale
cnt    = [0]        # pixel count
colors = [None]     # visualization color per root

def find(x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def mean(x: int) -> float:
    x = find(x)
    return sumv[x] / max(1, cnt[x])

def union(a: int, b: int) -> int:
    a, b = find(a), find(b)
    if a == b:
        return a
    # union by size(assign the region with larger size to be the parent)
    if cnt[a] < cnt[b]:
        a, b = b, a
    parent[b] = a
    sumv[a] += sumv[b]
    cnt[a]  += cnt[b]
    # color: keep a's
    return a

def new_region(val: int) -> int:
    rid = len(parent)  # new id
    parent.append(rid)
    sumv.append(float(val))
    cnt.append(1)
    colors.append(list(np.random.random(size=3) * 255))
    return rid

def add_pixel(rid: int, val: int):
    rid = find(rid)
    sumv[rid] += float(val)
    cnt[rid]  += 1

# =========================
# Your label map
# =========================
all_ids_for_each_pixel = np.zeros((numofRows, numofCols), dtype=np.int32)

# =========================
# Main scan (fast segmentation)
# =========================
for i in range(numofRows):
    for j in range(numofCols):
        val = int(img[i, j])

        if i == 0 and j == 0:
            rid = new_region(val)
            all_ids_for_each_pixel[i, j] = rid
            continue

        # first row: compare only with left
        if i == 0:
            left_id = find(all_ids_for_each_pixel[i, j-1])
            diff_left = abs(val - mean(left_id))
            if diff_left <= threshold:
                all_ids_for_each_pixel[i, j] = left_id
                add_pixel(left_id, val)
            else:
                rid = new_region(val)
                all_ids_for_each_pixel[i, j] = rid
            continue

        # first col: compare only with top
        if j == 0:
            top_id = find(all_ids_for_each_pixel[i-1, j])
            diff_top = abs(val - mean(top_id))
            if diff_top <= threshold:
                all_ids_for_each_pixel[i, j] = top_id
                add_pixel(top_id, val)
            else:
                rid = new_region(val)
                all_ids_for_each_pixel[i, j] = rid
            continue

        # general: compare top and left
        top_id  = find(all_ids_for_each_pixel[i-1, j])
        left_id = find(all_ids_for_each_pixel[i, j-1])

        diff_top  = abs(val - mean(top_id))
        diff_left = abs(val - mean(left_id))
        diff_top_left = abs(mean(top_id) - mean(left_id))

        close_top  = (diff_top  <= threshold)
        close_left = (diff_left <= threshold)

        if close_left and close_top:
            # Case 4: close to both
            # 先歸到較近的那邊
            if diff_left <= diff_top:
                chosen = left_id
            else:
                chosen = top_id

            all_ids_for_each_pixel[i, j] = chosen
            add_pixel(chosen, val)
            #determine if top and left should be merged
            top_and_left_are_the_same = (diff_top_left <= threshold)

            # 若左右其實是不同 region且兩邊差距小於threshold，就合併
            if top_id != left_id and top_and_left_are_the_same:
                new_root = union(top_id, left_id)
                # 這個像素 label 也更新成合併後的 root
                all_ids_for_each_pixel[i, j] = new_root

        elif close_left and (not close_top):
            # Case 2: close only left
            all_ids_for_each_pixel[i, j] = left_id
            add_pixel(left_id, val)

        elif close_top and (not close_left):
            # Case 1: close only top
            all_ids_for_each_pixel[i, j] = top_id
            add_pixel(top_id, val)

        else:
            # Case 3: close to neither => new region
            rid = new_region(val)
            all_ids_for_each_pixel[i, j] = rid


# =========================
# Compress labels to final roots
# =========================
for i in range(numofRows):
    for j in range(numofCols):
        all_ids_for_each_pixel[i, j] = find(all_ids_for_each_pixel[i, j])

# =========================
# Small region removal (area < delta)
# =========================
H, W = all_ids_for_each_pixel.shape
neighbors = [(-1,0),(1,0),(0,-1),(0,1)]

def recompute_region_stats():
    # 重新統計每個 root 的 sumv/cnt（不改 parent 結構，只重算統計）
    for k in range(1, len(cnt)):
        sumv[k] = 0.0
        cnt[k] = 0
    for i in range(H):
        for j in range(W):
            r = find(all_ids_for_each_pixel[i, j])
            all_ids_for_each_pixel[i, j] = r
            sumv[r] += float(img[i, j])
            cnt[r] += 1

# 先確保目前統計是對的
recompute_region_stats()

havent_finished = True
prev_small_pixels = None
while havent_finished:
    small_pixels = 0

    for i in range(H):
        for j in range(W):
            rid = find(all_ids_for_each_pixel[i, j])

            if cnt[rid] >= delta:
                continue

            small_pixels += 1
            val = mean(rid)  

            best_mer = None
            smallest_diff = 256.0

            for di, dj in neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    nr = find(all_ids_for_each_pixel[ni, nj])
                    if nr == rid:#same region
                        continue
                    diff = abs(mean(nr) - val)
                    if diff < smallest_diff:
                        smallest_diff = diff
                        best_mer = nr

            # 找不到就不動（或退而求其次：選任一鄰居）
            if best_mer is not None:
                all_ids_for_each_pixel[i, j] = best_mer

    # 每輪掃完後：壓縮 label + 重算 cnt/sumv，讓下一輪判斷正確
    recompute_region_stats()

    # Stop when no small region is left, or when a sweep makes no progress
    # (pixels of adjacent small regions can keep swapping labels).
    if small_pixels == 0 or small_pixels == prev_small_pixels:
        havent_finished = False
    prev_small_pixels = small_pixels
        

# 再壓縮一次
for i in range(H):
    for j in range(W):
        all_ids_for_each_pixel[i, j] = find(all_ids_for_each_pixel[i, j])

# =========================
# Output visualization
# 1) 用 region mean 生成灰階分割結果
# 2) 用 random color 生成彩色 label 圖
# =========================
seg_gray = np.zeros((H, W), dtype=np.uint8)
seg_color = np.zeros((H, W, 3), dtype=np.uint8)

# 把 root 映射到顏色（只用 root 的 colors）
for i in range(H):
    for j in range(W):
        r = all_ids_for_each_pixel[i, j]
        r = find(r)
        seg_gray[i, j] = np.clip(mean(r), 0, 255).astype(np.uint8)
        seg_color[i, j] = np.array(colors[r], dtype=np.uint8)

plt.figure(figsize=(12, 4))
plt.subplot(1,3,1); plt.title("Original"); plt.imshow(img, cmap="gray"); plt.axis("off")
plt.subplot(1,3,2); plt.title("Segmented (mean gray)"); plt.imshow(seg_gray, cmap="gray"); plt.axis("off")
plt.subplot(1,3,3); plt.title("Segmented (random colors)"); plt.imshow(seg_color); plt.axis("off")
plt.tight_layout()
save_figure("baseline_fast_segmentation_gray.png")
