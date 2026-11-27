import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

np.random.seed(0)   # fixed seed so the figure is reproducible

# Create x[n] over n = -30 to 100 
n = np.arange(-30, 101)
x = np.zeros_like(n, dtype=float)
x[(n >= -10) & (n <= 20)] = 1
x[(n >= 50) & (n <= 80)] = 1

# Add noise to x[n]
def add_noise(x, an):
    noise = an * (np.random.rand(len(x)) - 0.5)
    return x + noise

# Create edge detection filter h[n]
def edge_filter(sigma, L):
    h = np.zeros(2 * L + 1)
    C = 1.0 / np.sum(np.exp(-sigma * np.arange(1, L + 1)))  # Normalization constant
    for i, k in enumerate(range(-L, L + 1)):
        if k < 0:
            sgn = -1
        elif k > 0:
            sgn = 1
        else:
            sgn = 0
        h[i] = C * sgn * np.exp(-sigma * abs(k))
    return h

# Convolve x1[n] with h[n] 
def detect_edge(x1, sigma, L):
    h = edge_filter(sigma, L)
    y = np.convolve(x1, h, mode='same')
    return y, h

#Try multiple σ and an values
sigma_list = [0.1, 8]
an_list = [0.1, 0.5]
L = 10

plt.figure(figsize=(12, 8))
for i, sigma in enumerate(sigma_list):
    for j, an in enumerate(an_list):
        x1 = add_noise(x, an)
        y, h = detect_edge(x1, sigma, L)

        plt.subplot(len(sigma_list), len(an_list), i * len(an_list) + j + 1)
        plt.plot(n, x1, label='x1[n] (noisy)')
        plt.plot(n, y, label='y[n] (edges)')
        plt.title(f'σ = {sigma}, an = {an}')
        plt.xlabel('n')
        plt.legend()
        plt.grid(True)

plt.tight_layout()
save_figure("edge_filter_1d.png")
