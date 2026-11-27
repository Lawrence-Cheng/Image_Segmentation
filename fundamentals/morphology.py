import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# Load the grayscale image
image = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)

# Define a structuring element (kernel)
kernel = np.ones((3, 3), np.uint8)

# (i) Erosion 8 times
eroded = cv2.erode(image, kernel, iterations=8)

# (ii) Dilation 8 times
dilated = cv2.dilate(image, kernel, iterations=8)

# (iii) Opening: erosion then dilation
opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=8)

# (iv) Closing: dilation then erosion
closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=8)

# --- Optional: show results ---
titles = ['Original', 'Eroded', 'Dilated', 'Opening', 'Closing']
images = [image, eroded, dilated, opening, closing]

plt.figure(figsize=(12, 6))
for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
save_figure("morphology.png")
