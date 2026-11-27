import cv2
import math
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

#  helpers 

def bilinear(mf, nf, I):
    
    H, W = I.shape
    m0 = int(np.floor(mf))
    n0 = int(np.floor(nf))
    
    a = mf - m0   
    b = nf - n0   
    return ((1-a)*(1-b)*I[m0,   n0  ] +
            a    *(1-b)*I[m0+1, n0  ] +
            (1-a)*b    *I[m0,   n0+1] +
            a    *b    *I[m0+1, n0+1])

def warp_affine_inverse(I, A, Cm, Cn):
    
    I = I.astype(np.float32)
    if I.max() > 1.5:   # normalize if uint8
        I = I / 255.0

    H, W = I.shape
    out = np.zeros((H, W), dtype=np.float32)

    A = np.asarray(A, dtype=np.float32).reshape(2, 2)
    Ainv = np.linalg.inv(A)
    C = np.array([[Cm], [Cn]], dtype=np.float32)

    for m2 in range(H):
        for n2 in range(W):
            p2 = np.array([[m2], [n2]], dtype=np.float32)
            q  = Ainv @ (p2 - C) + C  # q = [m1, n1]^T
            m1 = float(q[0, 0])
            n1 = float(q[1, 0])

            # inside image? 
            if 0 <= m1 < H-1 and 0 <= n1 < W-1:
                out[m2, n2] = bilinear(m1, n1, I)
            else:
                out[m2, n2] = 0.0

    # back to uint8 for display
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out

# load & set center 

image = cv2.imread(data_image("camera.png"),
                        cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError("Image path is incorrect.")

M, N = image.shape
Cm, Cn = (M - 1) / 2.0, (N - 1) / 2.0  # center (row, col)

# (a) rotation: clockwise 30° 

theta = math.radians(30.0)               # clockwise
A_rot = np.array([[math.cos(theta),  math.sin(theta)],   # [[a b],
                  [-math.sin(theta), math.cos(theta)]],  #  [c d]]
                 dtype=np.float32)

rotated = warp_affine_inverse(image, A_rot, Cm, Cn)

#  (b) shear: [[1,0],[0.3,1]] 

A_shear = np.array([[1.0, 0.0],
                    [0.3, 1.0]], dtype=np.float32)

sheared = warp_affine_inverse(image, A_shear, Cm, Cn)

# show 

plt.figure(figsize=(14,5))
plt.subplot(1,3,1); plt.imshow(image, cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(rotated,    cmap="gray"); plt.title("Clockwise 30°"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(sheared,    cmap="gray"); plt.title("Shear [[1,0],[0.3,1]]"); plt.axis("off")
plt.tight_layout(); save_figure("affine_transform.png")
