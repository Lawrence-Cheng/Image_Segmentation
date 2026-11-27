import cv2
import numpy as np
from common import data_image

# image x (reference) and image y (distorted copy)
image = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)
anotherImage = cv2.imread(data_image("camera_noisy.png"), cv2.IMREAD_GRAYSCALE)

# to prevent overflow
image = image.astype(np.float32)
anotherImage = anotherImage.astype(np.float32)

M , N = image.shape

# ---------- PSNR ----------
denominator = (((anotherImage - image) ** 2).sum()) / (M*N)
Xmax = 255
PSNR = 10*np.log10((Xmax**2)/denominator)
print(f"PSNR: {PSNR:.4f} dB")

# ---------- NRMSE ----------
# energy of x
denominator = (image ** 2).sum()
# energy of y - x
numerator = anotherImage - image
numerator = (numerator ** 2).sum()
NRMSE = (numerator / denominator)**(1/2)
print(f"NRMSE: {NRMSE:.6f}")

# ---------- SSIM (global statistics) ----------
# Compute means and variances
mu_x = np.mean(image)
mu_y = np.mean(anotherImage)
sigma_x_squ = np.var(image)
sigma_y_squ = np.var(anotherImage)

# Covariance
sigma_xy = np.mean((image - mu_x) * (anotherImage - mu_y))

# Cone, Ctwo and L
L = 255
Cone = 1 / (255 ** 0.5)
Ctwo = Cone

numerator = (2 * mu_x * mu_y + (L * Cone) ** 2) * (2 * sigma_xy + (L * Ctwo) ** 2)
denominator = (mu_x ** 2 + mu_y ** 2 + (L * Cone) ** 2) * (sigma_x_squ + sigma_y_squ + (L * Ctwo) ** 2)
SSIM = numerator / denominator
print(f"SSIM: {SSIM:.6f}")
