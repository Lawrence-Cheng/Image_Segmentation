import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

np.random.seed(0)   # fixed seed so the figure is reproducible

# Parameters
n = np.arange(-50, 101)  # n from -50 to 100 → total 151 samples
L = 20                   # Filter half-length
sigma_list = [0.1, 5]    # Try two sigma values
an_list = [0.1, 0.5]     # Try two noise amplitudes

# Define smoother filter
def smoother_filter(sigma, L):
    h = np.array([np.exp(-sigma * abs(k)) for k in range(-L, L+1)])
    h = h / np.sum(h)  # Normalize
    return h

# Generate noisy signal: x1[n] = 0.1*n + noise
def generate_signal(n, an):
    clean = 0.1 * n
    noise = an * (np.random.rand(len(n)) - 0.5)
    return clean + noise

# Apply smoothing filter
def smoothen(x1, h):
    return np.convolve(x1, h, mode='same')

# Plot
plt.figure(figsize=(12, 8))
plot_idx = 1
for sigma in sigma_list:
    h = smoother_filter(sigma, L)
    for an in an_list:
        x1 = generate_signal(n, an)
        y = smoothen(x1, h)

        plt.subplot(len(sigma_list), len(an_list), plot_idx)
        plt.plot(n, x1, label='Noisy $x_1[n]$')
        plt.plot(n, y, label='Smoothed $y[n]$')
        plt.title(rf"$\sigma$ = {sigma}, an = {an}")
        plt.xlabel('n')
        plt.grid(True)
        plt.legend()
        plot_idx += 1

plt.tight_layout()
save_figure("smoothing_filter_1d.png")
