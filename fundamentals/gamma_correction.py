import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import data_image, save_figure

# read image in BGR and convert it to RGB
image_BGR = cv2.imread(data_image("astronaut.png"))
image_RGB = cv2.cvtColor(image_BGR, cv2.COLOR_BGR2RGB)

#  OpenCV uses YCrCb
image_YCrCb = cv2.cvtColor(image_RGB, cv2.COLOR_RGB2YCrCb)  

#Get Y, Cr, Cb of the image
Y , Cr , Cb = cv2.split(image_YCrCb)

#calculations for darken and lighten 
Y = Y.astype(np.float32)
#alpha = 1/5 for lighten; alpha = 5 for darken 
alphaforlighten = 1/5
Y_lighten = 255 * ((Y / 255 ) ** alphaforlighten)
Y_lighten = np.clip(Y_lighten,0,255).astype(np.uint8)
alphafordarken = 5
Y_darken = 255 * ((Y / 255) ** alphafordarken)  
Y_darken = np.clip(Y_darken,0,255).astype(np.uint8)


# merge and convert back to RGB (from Y, Cr, Cb)
image_YCrCb_lighten = cv2.merge([Y_lighten, Cr, Cb])
image_RGB_lighten = cv2.cvtColor(image_YCrCb_lighten, cv2.COLOR_YCrCb2RGB)

image_YCrCb_darken = cv2.merge([Y_darken, Cr, Cb])
image_RGB_darken = cv2.cvtColor(image_YCrCb_darken, cv2.COLOR_YCrCb2RGB)


#show the result
plt.figure(figsize=(12, 4.4))
plt.subplot(1,3,1)
plt.title("Original")
plt.imshow(image_RGB)

plt.subplot(1,3,2)
plt.title("Lighten (gamma = 1/5)")
plt.imshow(image_RGB_lighten)

plt.subplot(1,3,3)
plt.title("Darken (gamma = 5)")
plt.imshow(image_RGB_darken)

plt.tight_layout()
save_figure("gamma_correction.png")
