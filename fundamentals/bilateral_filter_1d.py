import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

np.random.seed(0)   # fixed seed so the figure is reproducible

def bilateral_filter_1d(y, k1=0.3, k2=5.0, L=10):
   
    y = np.asarray(y, dtype=np.float64)
    N = y.size
    x0 = np.empty_like(y)

    offs = np.arange(-L, L+1)
    spatial = np.exp(-k1 * offs**2)  # length 2L+1
    #print(spatial)

    for n in range(N):
        m0 = max(0, n - L)
        m1 = min(N - 1, n + L)
        m  = np.arange(m0, m1 + 1)

        s = spatial[(m - n) + L]                 # align offsets
        r = np.exp(-k2 * (y[n] - y[m])**2)       # range weights
        w = s * r                                # combined weights

        W = w.sum()
        x0[n] = (w @ y[m]) / W if W > 0 else y[n]
    return x0

#  step signal with noise
N = 101  # n = 0..100
x = np.zeros(N, dtype=float)
x[:51] = 1.0           # 0..50 -> 1, 51..100 -> 0 (edge near 50/51)

#rng = np.random.default_rng(0)
#y = x + 0.10 * rng.standard_normal(N)  # noisy observation
noise = 0.05 * np.random.randn(N)
y = x + noise

x_bi = bilateral_filter_1d(y, k1=0.3, k2=5.0, L=10)
#x_bi = bilateral_filter_1d(y, k1=0.3, k2=5.0, L=10)

# visualize
plt.figure(figsize=(9,4))
plt.plot(y,  label='noisy y[n]', lw=1, alpha=0.7)
plt.plot(x_bi, label='bilateral x0[n]', lw=2)
plt.plot(x,  '--', label='clean x[n]', lw=2)
plt.legend(); plt.title('1-D Bilateral Filter (k1=0.3, k2=5, L=10)')
plt.xlabel('n'); plt.tight_layout(); save_figure("bilateral_filter_1d.png")
