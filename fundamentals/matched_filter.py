import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# 1. Parameters & base axis
L = 10
n = np.arange(-L, L + 1)


# 2. Define signals
ramp = n / L
inv_ramp = -n / L
sine = np.sin(n)
step = np.ones_like(n)

signals = {
    "Ramp": ramp,
    "Inverse Ramp": inv_ramp,
    "Sine": sine,
    "Step": step
}


# 3. Define matched filter h[n] and mean-normalized version
h = n / L
h1 = h - np.mean(h)
h1_energy = np.sum(h1 ** 2)


# 4. Setup plots
fig, axs = plt.subplots(4, 2, figsize=(12, 12))


# 5. Process each signal using P37 formula
for i, (name, x) in enumerate(signals.items()):
    y = np.zeros_like(x, dtype=float)

    for k in range(L, len(x)-L):
        x_win = x[k-L : k+L+1]
        x_mean = np.mean(x_win)
        x1 = x_win - x_mean
        numerator = np.sum(x1 * h1)
        denom = np.sqrt(np.sum(x1**2) * h1_energy)
        y[k] = numerator / denom if denom > 0 else 0

    
    # 6. Stem plot: original signal
    axs[i, 0].stem(n, x, basefmt=" ")  # removed use_line_collection
    axs[i, 0].set_title(f"{name} signal")
    axs[i, 0].grid(True)

    
    # 7. Stem plot: matched filter output
    axs[i, 1].stem(n, y, linefmt='r', markerfmt='ro', basefmt=" ")  # removed use_line_collection
    axs[i, 1].set_title(f"Matched filter output y[n] ({name})")
    axs[i, 1].grid(True)

plt.tight_layout()
save_figure("matched_filter.png")
