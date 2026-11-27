import cv2
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2
from common import data_image, save_figure

# ---- 1) Load image (grayscale, float32 in [0,1]) ----
image_path = data_image("camera.png")
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError(f"Could not read image at: {image_path}")
image = image.astype(np.float32) / 255.0

# ---- 2) Build Gaussian-like blur kernel (21x21) ----
L = 10
m = np.arange(-L, L + 1)
n = np.arange(-L, L + 1)
M, N = np.meshgrid(m, n, indexing="ij")
kernel = np.exp(-0.1 * (M**2 + N**2)).astype(np.float32)
kernel /= kernel.sum()  # normalize

# ---- 3) Blur with OpenCV (no SciPy dtype problems) ----
blurred = cv2.filter2D(image, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT)

# ---- 4) Add two noise levels ----
rng = np.random.default_rng(0)
noise_low  = rng.normal(0, 0.01, image.shape).astype(np.float32)
noise_high = rng.normal(0, 0.05, image.shape).astype(np.float32)
blurred_low_noise  = np.clip(blurred + noise_low,  0, 1)
blurred_high_noise = np.clip(blurred + noise_high, 0, 1)

# ---- 5) Pad kernel to image size (for FFT domain equalizer) ----
kh, kw = kernel.shape
H, W = image.shape
padded_kernel = np.zeros_like(image, dtype=np.float32)
padded_kernel[:kh, :kw] = kernel
# center the kernel (so its impulse is at [0,0] in frequency)
padded_kernel = np.roll(padded_kernel, -kh//2, axis=0)
padded_kernel = np.roll(padded_kernel, -kw//2, axis=1)

# ---- 6) FFTs ----
K = fft2(padded_kernel)
K_conj = np.conj(K)

def wiener_equalizer(Y, K, C):
    # H = K* / (|K|^2 + C)
    H = K_conj / (np.abs(K)**2 + C)
    X_hat = H * Y
    return np.real(ifft2(X_hat))

# ---- 7) Restore with two C values on two noise levels ----
Y_low  = fft2(blurred_low_noise)
Y_high = fft2(blurred_high_noise)

restored_low_C001  = wiener_equalizer(Y_low,  K, C=0.001)
restored_low_C02   = wiener_equalizer(Y_low,  K, C=0.2)
restored_high_C001 = wiener_equalizer(Y_high, K, C=0.001)
restored_high_C02  = wiener_equalizer(Y_high, K, C=0.2)

# ---- 8) Show results ----
fig, axs = plt.subplots(3, 3, figsize=(15, 12))
axs[0, 0].imshow(image, cmap='gray');              axs[0, 0].set_title("Original")
axs[0, 1].imshow(blurred_low_noise, cmap='gray');  axs[0, 1].set_title("Blur + Low Noise")
axs[0, 2].imshow(blurred_high_noise, cmap='gray'); axs[0, 2].set_title("Blur + High Noise")

axs[1, 0].imshow(restored_low_C001, cmap='gray');  axs[1, 0].set_title("Restored (Low Noise, C=0.001)")
axs[1, 1].imshow(restored_low_C02,  cmap='gray');  axs[1, 1].set_title("Restored (Low Noise, C=0.2)")
axs[1, 2].axis('off')

axs[2, 0].imshow(restored_high_C001, cmap='gray'); axs[2, 0].set_title("Restored (High Noise, C=0.001)")
axs[2, 1].imshow(restored_high_C02,  cmap='gray'); axs[2, 1].set_title("Restored (High Noise, C=0.2)")
axs[2, 2].axis('off')

for ax in axs.ravel(): ax.axis('off')
plt.tight_layout(); save_figure("wiener_deblurring.png")
