import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# Both images are grayscale and have the same shape
image_low = cv2.imread(data_image("astronaut.png"), cv2.IMREAD_GRAYSCALE)   # supplies the low frequencies
image_high = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)     # supplies the high frequencies

M , N = image_low.shape
th = min(M, N) / 30

# create masks
# In the unshifted 2D FFT, the low frequencies sit at the four corners.
lowfreq_mask = np.zeros((M,N),dtype = np.uint32)
for m in range(M):
    for n in range(N):
        if (m+n <= th or M-m+n <= th or M-m+N-n <= th or m+N-n <= th ):
            lowfreq_mask[m][n] = 1
highfreq_mask = np.zeros((M,N), dtype = np.uint32 )
for m in range(M):
    for n in range(N):
        if  not (m+n <= th or M-m+n <= th or M-m+N-n <= th or m+N-n <= th ):
            highfreq_mask[m][n] = 1

# Perform 2D FFT
fft_image_low = np.fft.fft2(image_low)
fft_image_high = np.fft.fft2(image_high)

l = np.multiply(fft_image_low, lowfreq_mask)
h = np.multiply(fft_image_high, highfreq_mask)

result = h + l
result = np.fft.ifft2(result)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1); plt.imshow(image_low, cmap="gray"); plt.title("Image A (low frequencies kept)"); plt.axis("off")
plt.subplot(1, 3, 2); plt.imshow(image_high, cmap="gray"); plt.title("Image B (high frequencies kept)"); plt.axis("off")
plt.subplot(1, 3, 3); plt.imshow(np.real(result), cmap="gray"); plt.title("Fused image"); plt.axis("off")
plt.tight_layout()
save_figure("fourier_image_fusion.png")
