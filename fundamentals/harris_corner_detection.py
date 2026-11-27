import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import  convolve2d  
from scipy.ndimage import  convolve1d
from common import data_image, save_figure

def local_maxima_bruteforce(R, ksz=3, T=0.0):
   
    assert ksz % 2 == 1 and ksz >= 3
    r = ksz // 2
    H, W = R.shape
    peaks = np.zeros_like(R, dtype=bool)

    for i in range(r, H - r):
        for j in range(r, W - r):
            patch = R[i - r : i + r + 1, j - r : j + r + 1]
            c = R[i, j]
            if c > T and c == np.max(patch):
                peaks[i, j] = True
    return peaks

def gaussian_window(radius=10, sigma=2.0):
    u = np.arange(-radius, radius + 1, dtype=np.float32)
    U, V = np.meshgrid(u, u, indexing="ij")
    w = np.exp(-(U*U + V*V) / (2.0 * sigma * sigma)).astype(np.float32)
    w /= w.sum()  # normalize
    return w

def smooth_with_window(img, w):
    
    return convolve2d(img, w, mode="same", boundary="symm")

def harris_corners_gray(I, sigma=1.5, k=0.06, thresh_rel=0.01, nms_ksize=3, radius=None):
   
    # float32 in [0,1]
    I = I.astype(np.float32)
    if I.max() > 1.5:  # likely 0..255
        I /= 255.0

    
    dx = np.array([-1., 0., 1.])
    Ix = convolve1d(I, dx, axis=1, mode="reflect")
    Iy = convolve1d(I, dx, axis=0, mode="reflect")
    #Ix = cv2.Sobel(I, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT101) / 8.0
    #Iy = cv2.Sobel(I, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT101) / 8.0

    w = gaussian_window()

    # Second-moment smoothing
    A = smooth_with_window(Ix * Ix, w)   # <Ix^2>
    B = smooth_with_window(Iy * Iy, w)   # <Iy^2>
    C = smooth_with_window(Ix * Iy, w)   # <Ix Iy>

    # Harris response
    R = (A * B - C * C) - k * ((A + B) ** 2)

    # Threshold + NMS
    Rpos = np.maximum(R, 0)
    if Rpos.max() <= 0:
        return np.array([], dtype=int), np.array([], dtype=int), R
    T = float(thresh_rel) * float(Rpos.max())
    #ksz = nms_ksize | 1
    ksz = 3
    peaks = local_maxima_bruteforce(R, ksz, T)
    ys, xs = np.where(peaks)
    return ys, xs, R


if __name__ == "__main__":
    img = cv2.imread(data_image("camera.png"), cv2.IMREAD_GRAYSCALE)
    ys, xs, R = harris_corners_gray(img, sigma=1.5, k=0.04, thresh_rel=0.01, nms_ksize=3)
    print(f"Detected {len(xs)} corners")
    
    #
    fig,ax = plt.subplots(1,2,figsize=(12,6))
    ax[0].imshow(img,cmap='gray')
    ax[1].imshow(img,cmap='gray')
    ax[1].scatter(xs,ys,s=12,facecolors="yellow",marker="x")
    for a in ax: a.axis('off')
    ax[0].set_title('Original')
    ax[1].set_title(f'Harris corners ({len(xs)})')
    plt.tight_layout()
    save_figure("harris_corner_detection.png")
    

