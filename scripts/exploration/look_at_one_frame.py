import cv2
import numpy as np

path = "data/raw/cholecseg8k/video01/video01_00080/frame_80_endo.png"   # <- one raw frame

img = cv2.imread(path)
if img is None:
    raise FileNotFoundError(f"Could not read image: {path}")

print("type:", type(img))
print("shape:", img.shape)      # (height, width, channels)?
print("dtype:", img.dtype)
print("min / max:", img.min(), img.max())
print("pixel at row 240, col 427:", img[240, 427])

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print("same pixel after BGR->RGB:", rgb[240, 427])

cv2.imwrite("outputs/as_read.png", img)
cv2.imwrite("outputs/channels_swapped.png", rgb)