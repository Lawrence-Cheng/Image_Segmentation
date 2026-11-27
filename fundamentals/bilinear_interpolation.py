import cv2
import math
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

image = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)
m , n = image.shape
M = int(1.5 * m )
N = int(1.6 * n )

newImg = np.empty((M,N))
for i in range(M):
    for j in range(N):
        m_one = i / 1.5
        n_one = j / 1.6
        m_zero = math.floor(m_one)
        n_zero = math.floor(n_one)
        if m_zero >= m - 1:
            m_zero = m - 2
        if n_zero >= n - 1:
            n_zero = n - 2

        a = m_one - m_zero
        b = n_one - n_zero
        newImg[i,j] = (1-a)*(1-b)*image[m_zero,n_zero]+a*(1-b)*image[m_zero+1,n_zero]+(1-a)*b*image[m_zero,n_zero+1]+a*b*image[m_zero+1, n_zero+1]


print(newImg.shape, image.shape)
fig, axes = plt.subplots(
    1, 2, figsize=(12, 6),
    gridspec_kw={'width_ratios': [n, N]}  # width ∝ image width
)
axes[0].imshow(image, cmap='gray'); axes[0].set_title(f"Original {m}x{n}")
axes[1].imshow(newImg,     cmap='gray'); axes[1].set_title(f"Bilinear interpolation {M}x{N}")

save_figure("bilinear_interpolation.png")
