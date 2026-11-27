import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# Step 1: Raw data
A = np.array([
    [2, -1, 3],
    [-1, 3, 5],
    [0, 2, 4],
    [4, -2, -1],
    [1, 0, 4],
    [-2, 5, 5]
])

# Step 2: Subtract mean
mean = np.mean(A, axis=0)

A_centered = A - mean

# Step 3: SVD
U, S, VT = np.linalg.svd(A_centered, full_matrices=False)
print("Singular values:", S)
# Step 4: Project onto top 2 PCs
A_pca = A_centered @ VT[:2].T

# Rank-1 approximation from the first singular triplet
rank1 = S[0] * np.outer(U[:, 0], VT[0, :]) + mean
print("Rank-1 approximation of A:\n", np.round(rank1, 3))

# Plot
plt.scatter(A_pca[:, 0], A_pca[:, 1])
plt.title("PCA Projection onto First 2 Principal Components")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True)
plt.axis("equal")
save_figure("pca_svd.png")
