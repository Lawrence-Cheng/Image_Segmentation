import numpy as np
import matplotlib.pyplot as plt
from common import save_figure


# ----- 1) Build the vectors: 1, n, n^2, n^3, n^4 sampled on n=0..10 -----
n = np.arange(0, 11, dtype=np.float64)          # grid: 0..10 (11 points)
V = np.vstack([n**k for k in range(5)]).T       # shape (11, 5), columns = degree 0..4

# ----- 2) Modified Gram–Schmidt (discrete inner product = sum over grid) -----
def modified_gram_schmidt(A):
    A = A.astype(np.float64)
    m, k = A.shape
    Q = np.zeros((m, k), dtype=np.float64)
    for j in range(k):
        v = A[:, j].copy()
        # subtract projections onto previous q's
        for i in range(j):
            rij = np.dot(Q[:, i], v)           # <q_i, v>
            v -= rij * Q[:, i]
        # normalize
        rjj = np.linalg.norm(v)                # sqrt(<v,v>)
        if rjj == 0:
            raise ValueError("Vectors are linearly dependent on this grid.")
        Q[:, j] = v / rjj
    return Q

Q = modified_gram_schmidt(V)                   # columns are orthonormal vectors

# ----- 3) Verify orthonormality -----
G = Q.T @ Q                                    # should be ~ identity
print("Gram matrix Q^T Q (should be I):\n", np.round(G, 6))

# Optional: show the orthonormal vectors
np.set_printoptions(precision=6, suppress=True, linewidth=120)
for j in range(Q.shape[1]):
    print(f"\nq{j}(n) samples (n=0..10):\n{Q[:, j]}")

# Plot the five orthonormal vectors
plt.figure(figsize=(9, 4.5))
for j in range(Q.shape[1]):
    plt.plot(n, Q[:, j], marker="o", label=f"q{j} (degree {j})")
plt.axhline(0, color="gray", lw=0.8)
plt.title("Orthonormal polynomial vectors from modified Gram-Schmidt")
plt.xlabel("n")
plt.legend(ncol=5, fontsize=8, loc="upper center")
plt.grid(True)
plt.tight_layout()
save_figure("gram_schmidt.png")
