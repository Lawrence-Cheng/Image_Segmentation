import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# Load image in grayscale
image = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)

# Sobel Kernels
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])
sobel_x = sobel_x / 4

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]])
sobel_y = sobel_y / 4

# Diagonal kernels
sobel_45 = np.array([[0, 1, 2],
                     [-1, 0, 1],
                     [-2, -1, 0]])
sobel_45 = sobel_45 / 2

sobel_135 = np.array([[2, 1, 0],
                      [1, 0, -1],
                      [0, -1, -2]])
sobel_135 = sobel_135 / 4
# Laplacian Operator
laplacian = np.array([[-1,-1,-1],
                      [-1,8,-1],
                      [-1,-1,-1]])
laplacian = laplacian / 8

# Apply with cv2.filter2D
edge_x = cv2.filter2D(image, -1, sobel_x)
edge_y = cv2.filter2D(image, -1, sobel_y)
edge_45 = cv2.filter2D(image, -1, sobel_45)
edge_135 = cv2.filter2D(image, -1, sobel_135)
edge_laplacian = cv2.filter2D(image, -1, laplacian)

plt.figure(figsize=(12, 6))
titles = ['Original', 'Sobel X', 'Sobel Y', 'Sobel 45°', 'Sobel 135°', 'Laplacian Operator']
edges = [image, edge_x, edge_y, edge_45, edge_135, edge_laplacian]

for i in range(6):
    plt.subplot(2, 3, i+1)
    plt.imshow(edges[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
save_figure("edge_detection.png")
